# SPDX-License-Identifier: MIT
"""The production window worked without a mouse, and what it tells a screen reader unasked.

``test_accessibility.py`` holds every control of every screen to a name, a Tab stop
and a focus ring. Here the whole shell runs at its opening size: each control is
reached by its object name, the keys do what a click does, text longer than its
pane scrolls, and the keyboard has somewhere to go when a problem's banner closes.
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, cast

import pytest
import shiboken6
from PySide6.QtCore import SIGNAL, QCoreApplication, QEvent, QObject, QPoint, QRect, Qt
from PySide6.QtGui import QAccessible, QGuiApplication, QKeyEvent, QWindow
from PySide6.QtQuick import QQuickItem, QQuickWindow
from PySide6.QtTest import QSignalSpy, QTest

from docsummarizer.acquisition import idle_download_info
from docsummarizer.model_manager import StructuredSummary, SummaryPoint, SummaryProgress
from docsummarizer.provenance import SourceSpan
from docsummarizer.ui.app import create_engine
from docsummarizer.ui.bridge import ConsoleBridge
from tests.acquisition_support import ModelsRoot, items_of, make_bridge
from tests.models_support import (
    FakeClock,
    FakeFactory,
    ReportingModel,
    hold_document,
    show_summary,
    stop_asked,
    wait_until,
)
from tests.test_accessibility import _name, focus_indicator, press, tab_order
from tests.test_models_qml import _five
from tests.test_ui_batch import _column, _make, _state
from tests.test_ui_batch_qml import (
    _EVERY_STATUS,
    _choose,
    _click,
    _process,
    _reason,
    _Recording,
    _row,
    _show_rows,
)
from tests.test_ui_qml_flow import _batch_screen, _Drag, _evaluate

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

_LOG = logging.getLogger(__name__)

_LONG = "The mill by the river ground corn for the whole valley. " * 120
_RAIL = {"rail_summary", "rail_extract", "rail_batch", "rail_config"}
_TYPES = {"summaryType_brief", "summaryType_detailed", "summaryType_structured"}
_BANNER = {"issueAction_summarize-again", "issueAction_open-log-folder", "issueDismiss"}


@pytest.fixture(scope="session", autouse=True)
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


@contextlib.contextmanager
def keyboard_window(bridge: ConsoleBridge) -> Generator[QQuickWindow, None, None]:
    """The production window around ``bridge`` at its opening size, accessibility on.

    A bridge that was never started shows the shell without the first-run panel.

    Yields:
        The shown window; its engine goes while the bridge lives.
    """
    app = QGuiApplication.instance()
    assert isinstance(app, QGuiApplication)
    QAccessible.setActive(True)
    engine, _ = create_engine(app, bridge=bridge)
    try:
        window = engine.rootObjects()[0]
        assert isinstance(window, QQuickWindow)
        window.resize(1240, 760)
        _ = window.grabWindow()
        yield window
    finally:
        shiboken6.delete(engine)
        QAccessible.setActive(False)


def _owner(item: QQuickItem | None) -> str:
    """The object name of ``item``, or of the nearest item round it that has one."""
    while item is not None and not item.objectName():
        item = cast("QQuickItem | None", item.parentItem())
    return "" if item is None else item.objectName()


def focus_owner(window: QQuickWindow) -> str:
    """The name of the control that has the keyboard, or of what it is a part of."""
    # The stubs promise an item; a window with nothing focused has none.
    return _owner(cast("QQuickItem | None", window.activeFocusItem()))


def tab_cycle(window: QQuickWindow, n: int) -> list[str]:
    """The names of the first ``n`` controls Tab visits, in order, as ``focus_owner`` has them."""
    return [_owner(item) for item in tab_order(window)[:n]]


def control(window: QQuickWindow, name: str) -> QQuickItem:
    """What takes the keyboard for the item called ``name``: itself, or the click area in it."""
    (item,) = [item for item in items_of(window) if item.objectName() == name]
    if item.property("activeFocusOnTab") is True:
        return item
    (area,) = [c for c in item.childItems() if c.property("activeFocusOnTab") is True]
    return area


def focus(window: QQuickWindow, name: str) -> None:
    """Give the keyboard to the control called ``name``, as Tab does."""
    control(window, name).forceActiveFocus(Qt.FocusReason.TabFocusReason)


def _cited(text: str) -> SummaryPoint:
    return SummaryPoint(text, SourceSpan(0, 5, "Hello", 1.0))


def _show(
    bridge: ConsoleBridge, kind: str, lead: str, *points: SummaryPoint, text: str = "Hello world."
) -> None:
    """A document of ``text`` and its summary, both on show."""
    hold_document(bridge, "mill.txt", text)
    summary = StructuredSummary(
        kind,
        lead,
        list(points),
        None,
        "rendered text",
        parts_total=1,
        parts_failed=0,
        cut_short=False,
        degraded_reason=None,
    )
    show_summary(bridge, summary)


def _raise_problem(bridge: ConsoleBridge, title: str = "The summary failed") -> None:
    actions = [bridge._action("summarize-again"), bridge._action("open-log-folder")]
    bridge._raise_issue("summary-failed", title, "Nothing was lost.", actions)


def test_tab_reaches_every_control_of_the_summary_screen() -> None:
    """With no document, and with a summary on show under a problem's banner.

    Mutation caught: a rail entry, a type or a point that is a bare mouse area.
    """
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        empty = tab_cycle(window, 100)
        _show(bridge, "detailed", "The lead.", _cited("A point"))
        _raise_problem(bridge)
        _ = window.grabWindow()
        loaded = tab_cycle(window, 100)
    _LOG.info("Tab order, empty: %s; loaded: %s", empty, loaded)
    due = {"themeToggle", *_RAIL}
    assert sorted((due | {"selectFileEmpty"}) - set(empty)) == []
    due |= {*_TYPES, *_BANNER, "selectFileLoaded", "unloadDocument", "keyPoint_0"}
    assert sorted(due - set(loaded)) == []
    # The banner comes before the screen it stands over.
    assert loaded.index("issueDismiss") < loaded.index("rail_summary")


def test_the_keys_do_what_a_click_does() -> None:
    """Return and Space work a point, the types, the theme, the rail and the banner."""
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        _show(bridge, "detailed", "The lead.", _cited("A point"))
        _raise_problem(bridge)
        _ = window.grabWindow()
        (screen,) = [i for i in items_of(window) if i.objectName() == "summaryScreen"]

        focus(window, "keyPoint_0")
        press(window, Qt.Key.Key_Return)
        assert screen.property("activePoint") == "POINT 1"

        focus(window, "summaryType_brief")
        press(window, Qt.Key.Key_Space)
        assert bridge.property("summaryType") == "brief"

        before = cast("object", bridge.property("appearance"))
        focus(window, "themeToggle")
        press(window, Qt.Key.Key_Return)
        assert bridge.property("appearance") != before

        focus(window, "rail_config")
        press(window, Qt.Key.Key_Return)
        assert window.property("activeScreen") == "config"

        focus(window, "issueDismiss")
        press(window, Qt.Key.Key_Space)
        assert bridge.property("issue") == {}
        wait_until(lambda: not bridge._active_workers, "at rest")


@pytest.mark.parametrize("pane", ["sourcePane", "summaryPane"])
def test_long_text_scrolls_by_keyboard(pane: str) -> None:
    """The document's text and a Brief longer than its pane take a Tab stop and the scroll keys.

    Mutation caught: a pane only the wheel can scroll, which hides its end from
    who has no mouse; one that scrolls past either end.
    """
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        _show(bridge, "brief", _LONG, text=_LONG)
        _ = window.grabWindow()
        area = control(window, pane)
        assert pane in tab_cycle(window, 100)
        end = cast("float", area.property("contentHeight")) - area.height()
        height = area.height()
        assert end > height
        focus(window, pane)
        places: list[float] = []
        for key in (
            Qt.Key.Key_Up,
            Qt.Key.Key_Down,
            Qt.Key.Key_PageDown,
            Qt.Key.Key_PageUp,
            Qt.Key.Key_End,
            Qt.Key.Key_PageDown,
            Qt.Key.Key_Home,
        ):
            press(window, key)
            places.append(cast("float", area.property("contentY")))
    top, line, page, back, last, past, home = places
    assert (top, home, last, past) == (0, 0, pytest.approx(end), pytest.approx(end))
    assert back == pytest.approx(line)
    # A page keeps some of the last one in sight.
    assert 0 < line < page - line < height


def test_short_text_takes_no_tab_stop() -> None:
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        _show(bridge, "brief", "The lead.")
        _ = window.grabWindow()
        assert {"sourcePane", "summaryPane"} & set(tab_cycle(window, 100)) == set()


def test_the_scroll_keys_work_from_inside_a_pane() -> None:
    """From a point the keyboard is on, and from source text that was clicked.

    Mutation caught: the keys handled only while the pane itself has the keyboard.
    """
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        _show(bridge, "detailed", _LONG, _cited("A point"), text=_LONG)
        _ = window.grabWindow()
        source, summary = control(window, "sourcePane"), control(window, "summaryPane")
        focus(window, "keyPoint_0")
        shown = cast("float", summary.property("contentY"))
        press(window, Qt.Key.Key_Home)
        from_point = cast("float", summary.property("contentY"))
        inside = source.mapToScene(source.boundingRect().center()).toPoint()
        QTest.mouseClick(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, inside)
        press(window, Qt.Key.Key_PageDown)
        from_text = cast("float", source.property("contentY"))
    assert shown > 0
    assert from_point == 0
    assert from_text > 0


@pytest.mark.parametrize(
    ("before", "screen", "after"),
    [
        ("selectFileLoaded", "summary", "selectFileLoaded"),
        # Gone from sight with its screen: the next control in Tab order.
        ("selectFileLoaded", "config", "rail_summary"),
        ("", "summary", "rail_summary"),
    ],
)
@pytest.mark.parametrize("ends", ["dismissed", "over"])
def test_the_keyboard_goes_back_when_the_banner_closes(
    before: str, screen: str, after: str, ends: str
) -> None:
    """To the control it came from, whether the user dismissed the problem or it ended by itself.

    Mutation caught: focus left on a button that is gone, so that the next Tab
    starts from nowhere.
    """
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        _show(bridge, "brief", "The lead.")
        _raise_problem(bridge)
        _ = window.grabWindow()
        if before:
            focus(window, before)
        if ends == "dismissed":
            focus(window, "issueDismiss")
            _ = window.setProperty("activeScreen", screen)
            press(window, Qt.Key.Key_Space)
        else:
            focus(window, "issueAction_open-log-folder")
            _ = window.setProperty("activeScreen", screen)
            bridge.dismissIssue()
        assert bridge.property("issue") == {}
        assert focus_owner(window) == after
        wait_until(lambda: not bridge._active_workers, "at rest")


def test_a_banner_that_closes_takes_no_keyboard_from_elsewhere() -> None:
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        _raise_problem(bridge)
        _ = window.grabWindow()
        focus(window, "issueDismiss")
        focus(window, "rail_batch")
        bridge.dismissIssue()
        assert focus_owner(window) == "rail_batch"


def _told(window: QQuickWindow, name: str) -> QSignalSpy:
    """What the item called ``name`` gives the shell to announce, from now on."""
    (item,) = [item for item in items_of(window) if item.objectName() == name]
    # The stubs ask for bytes; PySide takes only what its own SIGNAL() returns, a str.
    return QSignalSpy(item, cast("bytes", cast("object", SIGNAL("announced(QString)"))))


def _words(spy: QSignalSpy) -> list[str]:
    return [cast("str", spy.at(index)[0]) for index in range(spy.count())]


def test_a_problem_is_announced_as_it_appears() -> None:
    """Each problem once and whole, the same one again after it was dismissed.

    Mutation caught: a banner that only has an alert's role; a problem that
    takes another's place told as the new title with the old detail.
    """
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        spy = _told(window, "issueBanner")
        _raise_problem(bridge)
        bridge.dismissIssue()
        _raise_problem(bridge)
        bridge._raise_issue("save-failed", "The save failed", "The disk is full.", [])
        told = _words(spy)
    failed = "The summary failed. Nothing was lost."
    assert told == [failed, failed, "The save failed. The disk is full."]


def _button(window: QQuickWindow, name: str) -> QQuickItem:
    """The button on show that a screen reader calls ``name``."""
    (button,) = [
        item
        for item in items_of(window)
        if item.inherits("QQuickAbstractButton") and item.isVisible() and _name(item) == name
    ]
    return button


def _press_button(window: QQuickWindow, name: str) -> str:
    """Work the button called ``name`` by keyboard; the name of what has the keyboard then."""
    _button(window, name).forceActiveFocus(Qt.FocusReason.TabFocusReason)
    press(window, Qt.Key.Key_Space)
    return _focused(window)


def _focused(window: QQuickWindow) -> str:
    """What a screen reader calls the item with the keyboard, once the window is at rest."""
    QCoreApplication.processEvents()
    focused = window.activeFocusItem()
    return _name(focused) if focused.isVisible() else "out of sight"


def test_the_keyboard_goes_on_when_its_control_goes_away() -> None:
    """From Summarize to Stop, back when the run ends, and from Unload to Select File.

    Mutation caught: focus left on a control that is hidden or off, so that the
    next Tab starts at the top of the window again.
    """
    bridge, model = ConsoleBridge(), ReportingModel()
    with keyboard_window(bridge) as window:
        bridge._set_summarizer(model)
        hold_document(bridge, "mill.txt", "Hello world.")
        _ = window.grabWindow()
        places = [_press_button(window, "Summarize")]
        _ = _press_button(window, "Stop")
        model.finish()
        wait_until(lambda: not bridge.property("busy"), "stopped")
        places.append(_focused(window))
        stopped = cast("object", bridge.property("summaryState"))
        places.append(_press_button(window, "Summarize"))
        model.finish()
        wait_until(lambda: not bridge.property("busy"), "ended")
        places.append(_focused(window))
        focus(window, "unloadDocument")
        press(window, Qt.Key.Key_Space)
        places.append(_focused(window))
    assert stopped == "stopped"
    assert places == ["Stop", "Summarize", "Stop", "Regenerate", "Select File"]


def test_a_summary_that_ends_takes_no_keyboard_from_elsewhere() -> None:
    """Neither from the rail, nor from a control of the screen that is still there."""
    bridge, model = ConsoleBridge(), ReportingModel()
    kept: list[str] = []
    with keyboard_window(bridge) as window:
        bridge._set_summarizer(model)
        hold_document(bridge, "mill.txt", "Hello world.")
        for button, place in (("Summarize", "rail_summary"), ("Regenerate", "selectFileLoaded")):
            _ = _press_button(window, button)
            focus(window, place)
            model.finish()
            wait_until(lambda: not bridge.property("busy"), "ended")
            QCoreApplication.processEvents()
            kept.append(focus_owner(window))
    assert kept == ["rail_summary", "selectFileLoaded"]


def _visit(window: QQuickWindow, screen: str) -> None:
    """Open ``screen`` by a click in the rail, which leaves the keyboard where it is."""
    _click(window, control(window, f"rail_{screen}"))
    assert window.property("activeScreen") == screen
    QCoreApplication.processEvents()


@pytest.mark.parametrize("elsewhere", ["extract", "batch", "config"])
@pytest.mark.parametrize("ends", ["there", "before", "after"])
def test_no_key_reaches_the_summary_from_another_screen(elsewhere: str, ends: str) -> None:
    """Space neither stops a summary out of sight nor starts another; back there, it is as it was.

    The summary ends before the user leaves, while they are away or once they are
    back. Mutation caught: the keyboard left on Stop, or on Regenerate, of a screen
    that is hidden; one left on the hidden Stop of a run that ended meanwhile.
    """
    bridge, model = ConsoleBridge(), ReportingModel()

    def end() -> None:
        model.finish()
        wait_until(lambda: not bridge.property("busy"), "ended")
        QCoreApplication.processEvents()

    with keyboard_window(bridge) as window:
        bridge._set_summarizer(model)
        hold_document(bridge, "mill.txt", "Hello world.")
        _ = window.grabWindow()
        assert _press_button(window, "Summarize") == "Stop"
        if ends == "before":
            end()
        _visit(window, elsewhere)
        state = cast("object", bridge.property("summaryState"))
        holder = window.activeFocusItem()
        for key in (Qt.Key.Key_Space, Qt.Key.Key_Return):
            press(window, key)
            QCoreApplication.processEvents()
        away = (holder.isVisible(), stop_asked(bridge), bridge.property("summaryState") == state)
        if ends == "there":
            end()
        _visit(window, "summary")
        back = _focused(window)
        if ends == "after":
            end()
        done = cast("object", bridge.property("summaryState"))
    assert away == (True, False, True)
    assert back == ("Stop" if ends == "after" else "Regenerate")
    assert done == "done"


@pytest.mark.parametrize(
    ("screen", "name", "key"),
    [
        ("batch", "batchOverwriteToggle", Qt.Key.Key_Space),
        ("config", "_Light", Qt.Key.Key_Return),
        ("extract", "Search the text", Qt.Key.Key_X),
    ],
)
def test_a_control_of_a_hidden_screen_works_no_key(screen: str, name: str, key: Qt.Key) -> None:
    """Nor does the search field take what is typed elsewhere; back there, it goes on.

    Mutation caught: a control that keeps the keyboard with its screen out of
    sight; one that has lost it once the user is back; a screen that comes back
    in other colours.
    """
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        _ = window.setProperty("activeScreen", screen)
        hold_document(bridge, "mill.txt", "Hello world.")
        _ = window.grabWindow()
        if screen == "extract":
            inputs = [i for i in items_of(window) if i.inherits("QQuickTextInput")]
            (part,) = [item for item in inputs if _name(item) == name]
        else:
            part = control(window, name)
        _visit(window, "summary")  # every screen drawn once, its backdrop too
        _visit(window, screen)
        part.forceActiveFocus(Qt.FocusReason.TabFocusReason)

        def state() -> tuple[object, ...]:
            sources: tuple[tuple[QObject, str], ...] = (
                (part, "checked"),
                (part, "text"),
                (bridge, "appearance"),
            )
            return tuple(cast("object", source.property(name)) for source, name in sources)

        before, looks = state(), window.grabWindow()
        _visit(window, "summary")
        away = part.hasActiveFocus()
        typed = "x" if key == Qt.Key.Key_X else ""
        for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            event = QKeyEvent(kind, key, Qt.KeyboardModifier.NoModifier, typed)
            _ = QGuiApplication.sendEvent(window, event)
        after = state()
        _visit(window, screen)
        back = part.hasActiveFocus()
        shown = window.grabWindow()
        (bar,) = [item for item in items_of(window) if _name(item) == "Status"]
        top = round(bar.height())
        wait_until(lambda: not bridge._active_workers, "at rest")
    assert (away, back) == (False, True)
    assert after == before
    # Under the top bar, whose dot pulses. One pixel's rounding is none of the user's
    # business; a colour that changed is thousands.
    under = QRect(0, top, looks.width(), looks.height() - top)
    # `constBits` does not keep its image alive: both cuts need a name.
    first, second = looks.copy(under), shown.copy(under)
    pairs = zip(bytes(first.constBits()), bytes(second.constBits()), strict=True)
    assert sum(was != now for was, now in pairs) < 50


@pytest.mark.usefixtures("roomy_pool")
def test_a_batch_out_of_sight_goes_on_whatever_key_is_pressed(tmp_path: Path) -> None:
    """Mutation caught: Process All, which is Stop while a batch runs, worked from Summary."""
    bridge, model = ConsoleBridge(synchronous=False), ReportingModel()
    bridge._set_summarizer(model)
    with keyboard_window(bridge) as window:
        _ = window.setProperty("activeScreen", "batch")
        screen = _batch_screen(window)
        _choose(screen, "chooseFolder", _make(tmp_path / "in", "a.txt"))
        wait_until(lambda: _process(screen)[1], "the folder read")
        focus(window, "batchProcessButton")
        press(window, Qt.Key.Key_Space)
        wait_until(lambda: _state(bridge) == "running", "running")
        _visit(window, "summary")
        press(window, Qt.Key.Key_Space)
        QCoreApplication.processEvents()
        during = _state(bridge)
        model.finish()
        wait_until(lambda: _state(bridge) == "idle" and not bridge._active_workers, "ran")
    assert during == "running"
    assert _column(bridge, "status") == ["DONE"]


def _hold_by_mouse(window: QQuickWindow, item: QQuickItem) -> None:
    """Press the mouse on ``item`` and let it go elsewhere, which clicks nothing."""
    _ = window.grabWindow()
    middle = item.mapToScene(item.boundingRect().center()).toPoint()
    button, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    QTest.mousePress(window, button, none, middle)
    QTest.mouseRelease(window, button, none, QPoint(2, 2))


@pytest.mark.parametrize(
    ("start", "hand"),
    [
        ("Summarize", "key"),
        ("Summarize", "mouse"),
        ("Select File", "key"),
        ("Select File", "mouse"),
        ("drop", "mouse"),
        ("summaryType_brief", "mouse"),
    ],
)
def test_only_who_works_by_keyboard_is_taken_to_stop(tmp_path: Path, start: str, hand: str) -> None:
    """After a click or a drop Space stops nothing, on Summary too; after a key it is Stop's.

    Mutation caught: Stop given the keyboard whoever started the summary; a button
    worked by key once taken for one that always is.
    """
    path = tmp_path / "mill.txt"
    _ = path.write_text("Hello world.", encoding="utf-8")
    bridge, model = ConsoleBridge(), ReportingModel()
    with keyboard_window(bridge) as window:
        bridge._set_summarizer(model)
        if start in {"Summarize", "summaryType_brief"}:
            hold_document(bridge, "mill.txt", "Hello world.")
            _ = window.grabWindow()
            button = _button(window, "Summarize")
        else:
            button = _button(window, "Select File")
        # Come to by Tab either way, as the window opens with the keyboard on a button.
        before = tab_order(window)
        before[before.index(button) - 1].forceActiveFocus(Qt.FocusReason.TabFocusReason)
        press(window, Qt.Key.Key_Tab)
        assert button.hasActiveFocus()
        if start == "drop":
            drag = _Drag(window, path)
            assert drag.enter()
            assert drag.drop() is not None
        elif start == "Select File":
            if hand == "mouse":
                _hold_by_mouse(window, button)
            bridge.loadDocument(str(path))  # what the dialog's OK does
        elif hand == "mouse":
            _click(window, button if start == "Summarize" else control(window, start))
        else:
            press(window, Qt.Key.Key_Space)
        wait_until(lambda: bridge._request is not None, "running")
        place = _focused(window)
        press(window, Qt.Key.Key_Space)
        QCoreApplication.processEvents()
        stopped = stop_asked(bridge)
        model.finish()
        wait_until(lambda: not bridge.property("busy"), "ended")
        _ = window.grabWindow()
    assert (place == "Stop", stopped) == ((hand == "key"),) * 2


@pytest.mark.parametrize("how", ["click", "click beside it, then key", "not at all"])
def test_nothing_is_unloaded_or_stopped_by_a_key_after_a_drop(tmp_path: Path, how: str) -> None:
    """Unload has the keyboard, the mouse is used, another file is dropped: Space leaves it alone.

    Mutation caught: the keyboard left on Unload while that is out of sight, which
    comes back with the next document and throws it out.
    """
    path = tmp_path / "next.txt"
    _ = path.write_text("Hello world.", encoding="utf-8")
    bridge, model = ConsoleBridge(), ReportingModel()
    with keyboard_window(bridge) as window:
        bridge._set_summarizer(model)
        hold_document(bridge, "mill.txt", "Hello world.")
        _ = window.grabWindow()
        focus(window, "unloadDocument")
        if how == "click":
            _click(window, control(window, "unloadDocument"))
        elif how.startswith("click beside"):
            _hold_by_mouse(window, _button(window, "Copy"))
            press(window, Qt.Key.Key_Space)
        after = _focused(window)
        ring = window.activeFocusItem().property("visualFocus") is True
        _ = window.grabWindow()
        drag = _Drag(window, path)
        assert drag.enter()
        assert drag.drop() is not None
        wait_until(lambda: bridge._request is not None, "running")
        _ = _focused(window)
        press(window, Qt.Key.Key_Space)
        QCoreApplication.processEvents()
        left = (bridge.property("hasDoc"), stop_asked(bridge))
        model.finish()
        wait_until(lambda: not bridge.property("busy"), "ended")
    if how != "not at all":
        assert (after, ring) == ("Select File", True)
    assert left == (True, False)


def _hold(window: QQuickWindow, key: Qt.Key, *, releases: bool, repeats: int = 5) -> None:
    """Hold ``key`` until it has repeated; X11 sends a release with each repeat, Windows none."""
    none, up, down = Qt.KeyboardModifier.NoModifier, QEvent.Type.KeyRelease, QEvent.Type.KeyPress
    sent = [(down, False)]
    for _ in range(repeats):
        sent += [(up, True), (down, True)] if releases else [(down, True)]
    for kind, repeated in [*sent, (up, False)]:
        _ = QGuiApplication.sendEvent(window, QKeyEvent(kind, key, none, "", repeated))
        QCoreApplication.processEvents()


_HOLDS = pytest.mark.parametrize("releases", [False, True], ids=["windows", "x11"])
_WORKING_KEYS = pytest.mark.parametrize("key", [Qt.Key.Key_Space, Qt.Key.Key_Return])


@_HOLDS
def test_a_held_key_starts_a_summary_and_leaves_it_running(*, releases: bool) -> None:
    """Mutation caught: Stop, which has the keyboard next, worked by the same key press."""
    bridge, model = ConsoleBridge(), ReportingModel()
    with keyboard_window(bridge) as window:
        bridge._set_summarizer(model)
        hold_document(bridge, "mill.txt", "Hello world.")
        _ = window.grabWindow()
        _button(window, "Summarize").forceActiveFocus(Qt.FocusReason.TabFocusReason)
        _hold(window, Qt.Key.Key_Space, releases=releases)
        seen = (_focused(window), stop_asked(bridge))
        model.finish()
        wait_until(lambda: not bridge.property("busy"), "ended")
    assert seen == ("Stop", False)


@_HOLDS
@_WORKING_KEYS
def test_a_held_key_unloads_and_opens_no_dialog(key: Qt.Key, *, releases: bool) -> None:
    """Mutation caught: Select File, which has the keyboard next, worked by the same key press."""
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        hold_document(bridge, "mill.txt", "Hello world.")
        _ = window.grabWindow()
        (select,) = [i for i in items_of(window) if i.objectName() == "selectFileEmpty"]
        clicks = QSignalSpy(select, cast("bytes", cast("object", SIGNAL("clicked()"))))
        focus(window, "unloadDocument")
        _hold(window, key, releases=releases)
        seen = (bridge.property("hasDoc"), focus_owner(window), clicks.count())
    assert seen == (False, "selectFileEmpty", 0)


@_HOLDS
@_WORKING_KEYS
@pytest.mark.parametrize("name", ["batchOverwriteToggle", "themeToggle", "languageBox"])
def test_a_held_key_turns_a_control_once(name: str, key: Qt.Key, *, releases: bool) -> None:
    """It ends as one short press leaves it, though an even number of repeats would undo it.

    Mutation caught: a switch or a theme that flips with every repeat; a list
    that opens and closes for as long as the key is down.
    """
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        screen = "batch" if name.startswith("batch") else "config"
        _ = window.setProperty("activeScreen", screen)
        _ = window.grabWindow()
        part = control(window, name)

        def state() -> object:
            if name == "languageBox":
                return _evaluate(part, "popup.visible")
            source, value = (bridge, "appearance") if name == "themeToggle" else (part, "checked")
            return cast("object", source.property(value))

        def changes(repeats: int) -> list[object]:
            part.forceActiveFocus(Qt.FocusReason.TabFocusReason)
            seen: list[object] = [state()]
            _hold(window, key, releases=releases, repeats=repeats)
            return [*seen, state()]

        seen = [changes(repeats) for repeats in (0, 4, 5)]
        wait_until(lambda: not bridge._active_workers, "at rest")
    _LOG.info("%s: %s", name, seen)
    turns = [before != after for before, after in seen]
    # Return does not open a list that is closed, held or not.
    due = not (name == "languageBox" and key == Qt.Key.Key_Return)
    assert turns == [due] * 3


@_HOLDS
def test_a_held_arrow_or_tab_goes_on(*, releases: bool) -> None:
    """Mutation caught: every repeat ignored, so that a held arrow moves one language only."""
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        _ = window.setProperty("activeScreen", "config")
        _ = window.grabWindow()
        box = control(window, "languageBox")
        box.forceActiveFocus(Qt.FocusReason.TabFocusReason)
        before = cast("int", box.property("currentIndex"))
        _hold(window, Qt.Key.Key_Down, releases=releases)
        moved = cast("int", box.property("currentIndex")) - before
        order = [_owner(item) for item in tab_order(window)]
        order = order[order.index("rail_summary") :]
        focus(window, "rail_summary")
        _hold(window, Qt.Key.Key_Tab, releases=releases, repeats=3)
        reached = focus_owner(window)
        wait_until(lambda: not bridge._active_workers, "at rest")
    assert (moved, reached) == (6, order[4])


def test_config_comes_back_scrolled_to_where_it_was() -> None:
    """Mutation caught: a jump to the button last clicked, which gets the keyboard back."""
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        window.resize(1000, 520)
        _ = window.setProperty("activeScreen", "config")
        info = idle_download_info(state="missing", model_id="a", name="a", bytes_total=2e9)
        bridge._set_download_info(info)
        _hold_by_mouse(window, control(window, "configImport"))
        assert focus_owner(window) == "configImport"
        (config,) = [item for item in items_of(window) if item.objectName() == "configScreen"]
        (pane,) = [item for item in config.childItems() if item.inherits("QQuickFlickable")]
        top = cast("float", pane.property("contentY"))
        down = 200.0
        _ = pane.setProperty("contentY", down)
        _visit(window, "summary")
        _visit(window, "config")
        _ = window.grabWindow()
        assert focus_owner(window) == "configImport"
        there = cast("float", pane.property("contentY"))
        wait_until(lambda: not bridge._active_workers, "at rest")
    assert (top, there) == (0, pytest.approx(down))


@pytest.mark.usefixtures("roomy_pool")
@pytest.mark.parametrize("hand", ["key", "mouse"])
def test_a_row_listed_anew_on_return_has_the_ring_it_had(
    models_root: ModelsRoot, hand: str
) -> None:
    """A file came into the models folder meanwhile, so Config lists its rows anew.

    Mutation caught: the keyboard on a row's button without the ring that said so
    before; a ring for who clicked it.
    """
    _ = _five(models_root)
    bridge = make_bridge(FakeFactory(), synchronous=False)

    def at_rest() -> None:
        wait_until(lambda: not bridge._active_workers, "at rest")
        QCoreApplication.processEvents()
        _ = window.grabWindow()

    def ringed() -> tuple[str, bool]:
        item = window.activeFocusItem()
        rings = [i for i in items_of(window, item) if "FocusRing" in i.metaObject().className()]
        return _name(item), any(ring.isVisible() for ring in rings)

    with keyboard_window(bridge) as window:
        _ = window.setProperty("activeScreen", "config")
        at_rest()
        select = _button(window, "Select notes-model")
        select.forceActiveFocus(Qt.FocusReason.TabFocusReason)  # scrolled into the window
        if hand == "mouse":
            focus(window, "rail_config")
            _hold_by_mouse(window, select)
        before = ringed()
        _visit(window, "summary")
        model = (models_root.path / "notes-model.gguf").read_bytes()
        _ = (models_root.path / "another.gguf").write_bytes(model)
        _visit(window, "config")
        at_rest()
        assert _button(window, "Select another").isVisible()
        after = ringed()
    assert before == ("Select notes-model", hand == "key")
    assert after == before


@pytest.mark.parametrize("visit", [False, True])
@pytest.mark.parametrize("hand", ["key", "mouse", "mouse while the window was away"])
def test_the_ring_outlasts_another_window(hand: str, *, visit: bool) -> None:
    """Another program comes to the front and goes: the ring is where it was, for a key only.

    Mutation caught: a control that has the keyboard and does not show it; a ring for
    who clicked it, though a key had been there before.
    """
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        hold_document(bridge, "mill.txt", "Hello world.")
        window.requestActivate()
        wait_until(window.isActive, "in front")
        _ = window.grabWindow()
        select = control(window, "selectFileLoaded")

        def ringed() -> tuple[bool, bool]:
            inside = items_of(window, select)
            rings = [item for item in inside if "FocusRing" in item.metaObject().className()]
            return select.hasActiveFocus(), any(ring.isVisible() for ring in rings)

        focus(window, "selectFileLoaded")
        if hand != "key":
            focus(window, "unloadDocument")
        if hand == "mouse":
            _hold_by_mouse(window, select)
        if visit:
            _visit(window, "config")
            _visit(window, "summary")
        before = ringed()
        for _again in range(2):
            other = QWindow()
            other.show()
            other.requestActivate()
            wait_until(lambda: not window.isActive(), "away")
            away = ringed()
            if hand == "mouse while the window was away":
                _hold_by_mouse(window, select)
            window.requestActivate()
            wait_until(window.isActive, "back")
            _ = other.close()
            assert away == (False, False)
            assert ringed() == (True, hand == "key")
    assert before == (hand != "mouse while the window was away", hand == "key")


def test_a_toast_is_told_and_fits_the_window() -> None:
    """Each message once, also the same one again, whole for a screen reader however long.

    What the banner tells is not told again. Mutation caught: a message only
    drawn; one as wide as its text, which loses both ends.
    """
    bridge, short = ConsoleBridge(), "Summary copied"
    long = "Saved: " + "a long file name of a report " * 6 + ".docx"
    seen: list[tuple[str, object, bool]] = []
    with keyboard_window(bridge) as window:
        window.resize(1000, 520)
        wait_until(lambda: window.contentItem().width() == 1000, "laid out")
        spy = _told(window, "toast")
        (toast,) = [item for item in items_of(window) if item.objectName() == "toast"]
        (words,) = [item for item in items_of(window, toast) if item.inherits("QQuickText")]
        for message in (short, short, long):
            bridge.toast.emit(message)
            _ = window.grabWindow()
            box = toast.mapRectToScene(toast.boundingRect())
            inside = box.left() >= 0 and box.right() <= window.width()
            seen.append((_name(words), cast("object", words.property("truncated")), inside))
        _raise_problem(bridge)
        told = _words(spy)
    _LOG.info("toasts: %s", seen)
    assert told == [short, short, long]
    assert seen == [(short, False, True), (short, False, True), (long, True, True)]


def test_a_summary_is_announced_by_stage_and_at_its_end() -> None:
    """A new stage is told, a new part or estimate is not; so is the end.

    Mutation caught: the whole progress line told, which changes with every part.
    """
    bridge, model, clock = ConsoleBridge(), ReportingModel(), FakeClock()
    bridge._clock = clock
    with keyboard_window(bridge) as window:
        bridge._set_summarizer(model)
        hold_document(bridge, "mill.txt", "Hello world.")
        spy = _told(window, "summaryScreen")
        bridge.summarize()
        QCoreApplication.processEvents()
        for stage, step in (("reading", 0), ("reading", 1), ("reading", 2), ("writing", 0)):
            clock.now += 1  # reports closer together than this are shown as one
            model.report(SummaryProgress(stage, step, 3))
            QCoreApplication.processEvents()
        model.finish()
        wait_until(lambda: not bridge.property("busy"), "ended")
        QCoreApplication.processEvents()
        told = _words(spy)
        state = cast("object", bridge.property("summaryState"))
    _LOG.info("told: %s", told)
    assert state == "done"
    assert told == [
        "Starting the summary",
        "Reading the document",
        "Writing the summary",
        "The summary is ready",
    ]


def test_a_screen_reader_can_read_the_lead() -> None:
    """The announcement sends the reader to a summary: its text must be there to read."""
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        _show(bridge, "brief", "The mill closed.")
        names = [
            QAccessible.queryAccessibleInterface(item).text(QAccessible.Text.Name)
            for item in items_of(window)
            if item.inherits("QQuickText") and item.property("text") == "The mill closed."
        ]
    assert names == ["The mill closed."]


def _read_out(window: QQuickWindow, name: str) -> tuple[str, QAccessible.Role]:
    """What a screen reader says of the control called ``name``."""
    told = QAccessible.queryAccessibleInterface(control(window, name))
    return told.text(QAccessible.Text.Name).strip(), told.role()


@pytest.mark.usefixtures("roomy_pool")
def test_batch_controls_reachable_by_tab(tmp_path: Path) -> None:
    """Before a run, while a document's summary has the model, and after a run.

    Mutation caught: a Batch control the keyboard cannot reach, or one a screen
    reader cannot name.
    """
    bridge, model = _Recording(synchronous=False), ReportingModel()
    bridge._set_summarizer(model)
    types = cast("list[str]", bridge.property("summaryTypes"))
    formats = cast("list[dict[str, str]]", bridge.property("exportFormats"))
    idle = {
        "batchFolderButton",
        "batchOutputButton",
        "batchProcessButton",
        "batchRecursiveToggle",
        "batchOverwriteToggle",
        *(f"batchTypeControl_{kind}" for kind in types),
        *(f"batchFormatControl_{entry['ext']}" for entry in formats),
    }
    names: dict[str, str] = {}

    def walk() -> set[str]:
        _ = window.grabWindow()
        found = {name for name in tab_cycle(window, 100) if name.startswith("batch")}
        names.update({name: _read_out(window, name)[0] for name in found})
        return found

    with keyboard_window(bridge) as window:
        _ = window.setProperty("activeScreen", "batch")
        screen = _batch_screen(window)
        _choose(screen, "chooseFolder", _make(tmp_path / "in", "a.txt"))
        wait_until(lambda: _process(screen)[1], "the folder read")
        before = walk()
        assert before == idle

        hold_document(bridge)
        bridge.summarize()
        wait_until(lambda: _reason(screen).startswith("A summary is running."), "summarizing")
        during = walk()
        assert during == (idle - {"batchProcessButton"}) | {"batchStopSummary"}
        focus(window, "batchStopSummary")
        press(window, Qt.Key.Key_Space)
        model.finish()
        wait_until(lambda: _process(screen)[1], "the model free")

        focus(window, "batchProcessButton")
        press(window, Qt.Key.Key_Space)
        model.finish()
        wait_until(lambda: _state(bridge) == "idle" and not bridge._active_workers, "ran")
        after = walk()
    _LOG.info("before: %s; during: %s; after: %s; names: %s", before, during, after, names)
    assert after == (idle - {"batchProcessButton"}) | {"batchOpenOutputButton"}
    assert [name for name, words in names.items() if not words] == []
    assert (bridge.stops, len(bridge.asked)) == (["summary"], 1)
    assert _column(bridge, "status") == ["DONE"]


def _fill(bridge: ConsoleBridge, name: str, count: int) -> None:
    """Give the list called ``name`` that many entries, some higher than the others."""
    if name == "batchList":
        long = "The file is damaged. " * 20
        _show_rows(bridge, tuple(_row("FAILED", long if n % 5 else "") for n in range(count)))
    else:
        lines = [f"Line {n}. " + _LONG[: n % 5 * 400] for n in range(count)]
        hold_document(bridge, "mill.txt", "\n".join(lines))


def _in_sight(window: QQuickWindow, area: QQuickItem) -> list[tuple[int, float]]:
    """The number of each entry ``area`` shows and how far below its top edge it starts."""
    _ = window.grabWindow()
    entries = cast("QQuickItem", area.property("contentItem")).childItems()
    placed = [
        (cast("int", item.property("index")), item.mapToItem(area, 0, 0).y(), item.height())
        for item in entries
        if item.property("index") is not None
    ]
    return sorted((n, y) for n, y, height in placed if y + height > 0 and y < area.height())


@pytest.mark.parametrize("name", ["batchList", "extractList"])
def test_a_long_list_scrolls_by_keyboard(name: str) -> None:
    """A list longer than its pane takes a Tab stop, a name, a ring and the scroll keys.

    Mutation caught: a list only the wheel can scroll; a Tab stop with nothing to
    scroll; a page that skips entries, as the list took them for lower than they
    are; an End short of the last one.
    """
    bridge, count = ConsoleBridge(), 60
    with keyboard_window(bridge) as window:
        _ = window.setProperty("activeScreen", name.removesuffix("List"))
        _fill(bridge, name, 2)
        _ = window.grabWindow()
        short = tab_cycle(window, 100)
        _fill(bridge, name, count)
        _ = window.grabWindow()
        long = tab_cycle(window, 100)
        assert (name in short, name in long) == (False, True)
        area = control(window, name)
        ring = focus_indicator(window, area)
        said = _read_out(window, name)

        def go(key: Qt.Key) -> list[tuple[int, float]]:
            press(window, key)
            return _in_sight(window, area)

        def pages(key: Qt.Key, edge: str) -> list[list[int]]:
            """The entries in sight after each press of ``key``, until the ``edge`` is reached."""
            seen = [[n for n, _ in _in_sight(window, area)]]
            while not area.property(edge) and len(seen) < 100:
                seen.append([n for n, _ in go(key)])
            return seen

        top, line = go(Qt.Key.Key_Up)[0], go(Qt.Key.Key_Down)[0]
        there, back = go(Qt.Key.Key_PageDown)[0], go(Qt.Key.Key_PageUp)[0]
        last, past = go(Qt.Key.Key_End), go(Qt.Key.Key_PageDown)
        up = go(Qt.Key.Key_Up)
        home = go(Qt.Key.Key_Home)[0]
        down_pages = pages(Qt.Key.Key_PageDown, "atYEnd")
        up_pages = pages(Qt.Key.Key_PageUp, "atYBeginning")
        above = go(Qt.Key.Key_PageUp)[0]
        width, height = area.width(), area.height()
    _LOG.info("%s: %s", name, (top, line, there, back, last, past, up, home, above))
    assert ring >= round(2 * (width + height))
    assert said[0]
    assert said[1] == QAccessible.Role.List
    assert (top, home, above) == ((0, 0), (0, 0), (0, 0))
    assert (there[0], -there[1]) > (line[0], -line[1]) > (0, 0)
    assert back == (line[0], pytest.approx(line[1], abs=1))
    assert last[-1][0] == past[-1][0] == count - 1
    assert past[-1][1] == pytest.approx(last[-1][1], abs=1)
    assert past[-1][1] < up[-1][1]
    for seen, near in ((down_pages, count - 1), (up_pages, 0)):
        assert near in seen[-1]
        # Something of each page is still in sight on the next.
        assert [n for n, now in enumerate(seen[1:]) if not set(now) & set(seen[n])] == []


def test_a_running_batch_leaves_the_list_where_the_keys_put_it() -> None:
    """Mutation caught: a list that follows the file under way, or goes back to its top."""
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        _ = window.setProperty("activeScreen", "batch")
        rows = tuple(_row("QUEUED") for _ in range(60))
        _show_rows(bridge, rows)
        _ = window.grabWindow()
        area = control(window, "batchList")
        focus(window, "batchList")
        press(window, Qt.Key.Key_PageDown)
        places = [cast("float", area.property("contentY"))]
        for n in (0, 8, 59):  # above the rows on show, among them, below them
            _show_rows(bridge, (*rows[:n], _row("PROCESSING", step="1/4"), *rows[n + 1 :]))
            _ = window.grabWindow()
            places.append(cast("float", area.property("contentY")))
        assert focus_owner(window) == "batchList"
    assert places[0] > 0
    assert places == [places[0]] * 4


def test_a_screen_reader_is_told_how_far_a_batch_is() -> None:
    """The counts, the files done, the share of them and the bar, each as it is drawn.

    Mutation caught: a number that is only drawn, a bar without a value.
    """
    bridge = ConsoleBridge()
    with keyboard_window(bridge) as window:
        _ = window.setProperty("activeScreen", "batch")
        _show_rows(bridge, _EVERY_STATUS)
        bridge.batchProgress.emit(1, 5, "b.txt")
        _ = window.grabWindow()
        told: dict[str, str] = {}
        values: dict[str, float] = {}
        for item in items_of(window):
            name = item.objectName()
            if name in {"batchCounts", "batchDone", "batchPercent", "batchBar"}:
                accessible = QAccessible.queryAccessibleInterface(item)
                assert accessible.isValid(), name
                told[name] = accessible.text(QAccessible.Text.Name)
                if accessible.role() == QAccessible.Role.ProgressBar:
                    values[name] = item.property("value")
    assert told == {
        "batchCounts": "3 to run (1 failed, 1 stopped) · 1 skipped · 1 done",
        "batchDone": "1 / 5",
        "batchPercent": "20%",
        "batchBar": "Overall progress",
    }
    assert values == {"batchBar": pytest.approx(0.2)}


@pytest.mark.usefixtures("roomy_pool")
@pytest.mark.parametrize("start", ["key", "mouse", "key, then elsewhere"])
def test_the_keyboard_goes_to_the_output_folder_when_a_batch_is_done(
    tmp_path: Path, start: str
) -> None:
    """Process All goes off with nothing left to run; who left it before stays where they are.

    Mutation caught: a keyboard sent back to the window's first control, one taken
    from the rail, a focus ring after a click.
    """
    bridge, model = ConsoleBridge(synchronous=False), ReportingModel()
    bridge._set_summarizer(model)
    with keyboard_window(bridge) as window:
        _ = window.setProperty("activeScreen", "batch")
        screen = _batch_screen(window)
        _choose(screen, "chooseFolder", _make(tmp_path / "in", "a.txt"))
        wait_until(lambda: _process(screen)[1], "the folder read")
        if start == "mouse":
            _click(window, control(window, "batchProcessButton"))
        else:
            focus(window, "batchProcessButton")
            press(window, Qt.Key.Key_Space)
        if start.endswith("elsewhere"):
            focus(window, "rail_batch")
        model.finish()
        wait_until(lambda: _state(bridge) == "idle" and not bridge._active_workers, "ran")
        _ = window.grabWindow()
        QCoreApplication.processEvents()
        button = control(window, "batchOpenOutputButton")
        seen = (focus_owner(window), button.property("visualFocus"))
    assert _column(bridge, "status") == ["DONE"]
    expected = {
        "key": ("batchOpenOutputButton", True),
        "mouse": ("batchOpenOutputButton", False),
        "key, then elsewhere": ("rail_batch", False),
    }
    assert seen == expected[start]
