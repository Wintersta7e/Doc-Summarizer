# SPDX-License-Identifier: MIT
"""Config's model list and models-folder controls, on the production ``ConfigScreen.qml``."""

from __future__ import annotations

import dataclasses
import functools
import logging
import sys
import threading
from typing import TYPE_CHECKING, cast, get_args

import pytest
from PySide6.QtCore import QCoreApplication, QObject, QPoint, QPointF, QRectF, Qt, QUrl
from PySide6.QtGui import QAccessible, QGuiApplication
from PySide6.QtTest import QTest

from docsummarizer import native
from docsummarizer.acquisition import (
    AcquisitionCancelledError,
    AcquisitionError,
    FileStatus,
    TransferProgress,
    idle_download_info,
    read_sidecar,
    sidecar_path,
    verify,
)
from docsummarizer.model_manager import build_model_record
from docsummarizer.paths import redirected_app_data
from docsummarizer.settings import load_settings
from docsummarizer.ui.bridge import ConsoleBridge
from tests.acquisition_support import (
    ModelsRoot,
    fake_report,
    items_of,
    make_bridge,
    model_entry,
    screen_view,
    shown_texts,
)
from tests.models_support import WAIT_S, FakeFactory, GatedFactory, seed_models, wait_until
from tests.qml_fit import fit_report
from tests.test_models_bridge import (
    _A,
    _B,
    _C,
    _hold_summary,
    _on_download,
    _save_active,
    _settle,
    _started,
    _three,
    _warnings,
)
from tests.test_models_dir import _other, _save_folder
from tests.test_ui_flow import _no_engine
from tests.test_ui_startup import _REAL_PROBE

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from PySide6.QtGui import QAccessibleInterface, QColor
    from PySide6.QtQuick import QQuickItem, QQuickView

    from docsummarizer.acquisition import DownloadState

_LOG = logging.getLogger(__name__)
_OLD = "test-model-old"
_ACTIONS = ("modelRowSelect", "modelRowDownload", "modelRowRemove")
_FOLDER = ("modelsFolderChoose", "modelsFolderDefault")
# Shows about three model rows, so a control a few rows off is out of sight.
_SHORT_WINDOW = 300
# Wider than everything the top bar shows.
_WIDE_WINDOW = 1920


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _five(models_root: ModelsRoot, *, factory: FakeFactory | None = None) -> ConsoleBridge:
    """A bridge on ``a`` (loaded), ``b``, a retired unchecked model, a local and a refused file."""
    entries = [
        model_entry(_A),
        model_entry(_B, seed=1),
        model_entry(_OLD, retired=True, seed=2),
    ]
    models_root.use_catalog(*entries)
    _ = seed_models(
        models_root,
        verified=entries[:2],
        unchecked=entries[2:],
        local=["notes-model.gguf"],
        refused=["broken.gguf"],
    )
    _save_active(_A)
    _save_folder(models_root.path)
    return make_bridge(factory or FakeFactory())


def _named(root: QQuickItem, name: str) -> QQuickItem:
    (item,) = [item for item in items_of(root.window(), root) if item.objectName() == name]
    return item


def _screen(view: QQuickView) -> QQuickItem:
    return view.rootObject()


def _rows(view: QQuickView) -> dict[str, QQuickItem]:
    """Each model row on show, top to bottom, by the last part of its key."""
    _ = view.grabWindow()  # a list just rebuilt has all its rows at one height until laid out
    rows = [item for item in items_of(view) if item.objectName() == "modelRow" and item.isVisible()]
    _LOG.info("rows: %d", len(rows))
    assert rows
    rows.sort(key=lambda row: row.mapToScene(QPointF(0, 0)).y())
    return {
        cast("str", row.property("rowKey")).replace("\\", "/").split("/")[-1]: row for row in rows
    }


def _offers(row: QQuickItem) -> dict[str, str]:
    """The actions ``row`` shows: each one's name and its words."""
    actions = {name: _named(row, name) for name in _ACTIONS}
    return {
        name.removeprefix("modelRow"): cast("str", item.property("text"))
        for name, item in actions.items()
        if item.isVisible()
    }


def _text(row: QQuickItem, name: str) -> str | None:
    """What ``row``'s text ``name`` says; ``None`` when it is hidden."""
    item = _named(row, name)
    return cast("str", item.property("text")) if item.isVisible() else None


def _says_verified(view: QQuickView) -> list[str]:
    """The rows on show that say VERIFIED anywhere."""
    texts = {key: shown_texts(view, row) for key, row in _rows(view).items()}
    _LOG.info("row texts: %s", texts)
    return [key for key, shown in texts.items() if any("VERIFIED" in text for text in shown)]


def _asking(view: QQuickView, prop: str = "visible") -> bool:
    """Whether the Remove dialog shows (``opened``: its fade has ended).

    Looked up each time: its Python wrapper does not outlive a wait.
    """
    dialog = view.rootObject().findChild(QObject, "removeModelDialog")
    assert dialog is not None
    return cast("bool", dialog.property(prop))


def _in_window(item: QQuickItem) -> bool:
    scene = item.mapRectToScene(QRectF(0, 0, item.width(), item.height()))
    window = item.window()
    return QRectF(0, 0, window.width(), window.height()).contains(scene)


def _click(item: QQuickItem) -> None:
    """Click ``item`` with the mouse, scrolled into the window first."""
    _ = item.window().grabWindow()  # a frame settles the layout, so the click lands on it
    item.forceActiveFocus()
    wait_until(lambda: _in_window(item), "scrolled into the window")
    centre = item.mapToScene(QPointF(item.width() / 2, item.height() / 2)).toPoint()
    QTest.mouseClick(
        item.window(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, centre
    )


def _focused(view: QQuickView) -> QQuickItem:
    item = cast("QQuickItem | None", view.activeFocusItem())
    assert item is not None
    return item


def _tab_until(view: QQuickView, name: str, limit: int = 60) -> QQuickItem:
    """Press Tab until ``name`` has the keyboard."""
    for _ in range(limit):
        QTest.keyClick(view, Qt.Key.Key_Tab)
        if _focused(view).objectName() == name:
            return _focused(view)
    pytest.fail(f"Tab never reached {name}")


@pytest.mark.usefixtures("qapp")
def test_config_picker_labels(models_root: ModelsRoot) -> None:
    """Each row says what its file is and offers what it allows; Remove asks first.

    Mutation caught: a local row that shows its status word; the "not tested"
    label dropped; Select hidden after a failed load; a dialog without the path.
    """
    bridge = _five(models_root)
    b_path = models_root.path / f"{_B}.gguf"
    with screen_view(bridge, "ConfigScreen.qml") as view:
        rows = _rows(view)
        assert list(rows) == [_A, _B, _OLD, "broken.gguf", "notes-model.gguf"]
        status = {key: _text(row, "modelRowStatus") for key, row in rows.items()}
        assert status == {
            _A: "VERIFIED",
            _B: "VERIFIED",
            _OLD: "NOT YET CHECKED",
            "broken.gguf": "CANNOT BE USED",
            "notes-model.gguf": "IMPORTED · not tested by DocSummarizer",
        }
        for key in ("broken.gguf", "notes-model.gguf"):
            assert not [text for text in shown_texts(view, rows[key]) if "VERIFIED" in text]
        assert {key: _offers(row) for key, row in rows.items()} == {
            _A: {},
            _B: {"Select": "Select", "Remove": "Remove"},
            _OLD: {"Select": "Select", "Remove": "Remove"},
            "broken.gguf": {"Remove": "Remove"},
            "notes-model.gguf": {"Select": "Select", "Remove": "Remove"},
        }
        assert {key: _text(row, "modelRowActive") for key, row in rows.items() if key != _A} == (
            dict.fromkeys([_B, _OLD, "broken.gguf", "notes-model.gguf"])
        )
        assert _text(rows[_A], "modelRowActive") == "IN USE"
        reasons = [key for key, row in rows.items() if _text(row, "modelRowReason") is not None]
        assert reasons == ["broken.gguf"]
        assert "broken.gguf" in (_text(rows["broken.gguf"], "modelRowReason") or "")

        bridge._models.last_errors[_B] = "x"
        bridge.modelsChanged.emit()
        row = _rows(view)[_B]
        assert _text(row, "modelRowLastError") == "x"
        assert "Select" in _offers(row)

        _click(_named(row, "modelRowRemove"))
        assert _asking(view)
        asked = " ".join(shown_texts(view))
        assert str(b_path) in asked
        assert f"Delete {_text(row, 'modelRowName')}?" in asked
        assert b_path.exists()

        wait_until(lambda: _asking(view, "opened"), "open")
        _click(_named(view.contentItem(), "removeModelConfirm"))
        wait_until(lambda: not _asking(view), "closed")
        assert not b_path.exists()
        # A catalog model stays on offer once its file is gone.
        assert _offers(_rows(view)[_B]) == {"Download": "Download"}

        _click(_named(_rows(view)["broken.gguf"], "modelRowRemove"))
        wait_until(lambda: _asking(view, "opened"), "open")
        _click(_named(view.contentItem(), "removeModelConfirm"))
        wait_until(lambda: not _asking(view), "closed")
        assert list(_rows(view)) == [_A, _B, _OLD, "notes-model.gguf"]


@pytest.mark.usefixtures("qapp")
def test_picker_verified_only_with_a_completed_hash(models_root: ModelsRoot) -> None:
    """AC-P1-5-24: of a row per file status, only the file whose hash matched says VERIFIED.

    The damaged file has a record too: its hash ended, with another result.
    Mutation caught: an unchecked, partial, damaged or missing file's row
    that says VERIFIED.
    """
    good, unchecked, damaged, partial, _missing = entries = [
        model_entry(f"test-model-{name}", seed=seed)
        for seed, name in enumerate(["good", "unchecked", "damaged", "partial", "missing"])
    ]
    models_root.use_catalog(*entries)
    _ = seed_models(models_root, verified=[good], unchecked=[unchecked], local=["notes-model.gguf"])
    _ = models_root.write_damaged(damaged, smaller=False)
    _ = models_root.write_partial(partial, 40)
    _save_active(good.id)
    bridge = make_bridge(FakeFactory())
    listed = cast("list[dict[str, object]]", bridge.property("models"))
    with screen_view(bridge, "ConfigScreen.qml") as view:
        assert len(_rows(view)) == len(listed)
        assert _says_verified(view) == [good.id]
    assert {row["status"] for row in listed} == set(get_args(FileStatus))
    records = {entry.id: read_sidecar(models_root.file(entry)) for entry in entries}
    assert [key for key, record in records.items() if record] == [good.id, damaged.id]


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("record", ["removed", "signed elsewhere"])
def test_picker_drops_verified_without_its_own_record(
    record: str, models_root: ModelsRoot, tmp_path: Path
) -> None:
    """AC-P1-5-24: a file whose record is gone, or signed with another key, is not VERIFIED.

    The bytes stay the published ones and the model stays loaded. Mutation
    caught: presence taken for a check; a record accepted whoever signed it.
    """
    entry = model_entry(_A)
    models_root.use_catalog(entry)
    path = models_root.write_verified(entry)
    _save_active(_A)
    bridge = make_bridge(FakeFactory())
    with screen_view(bridge, "ConfigScreen.qml") as view:
        assert _says_verified(view) == [_A]
        if record == "removed":
            sidecar_path(path).unlink()
        else:
            with redirected_app_data(tmp_path / "elsewhere"):
                assert verify(entry, path, models_root.path) == "verified"
            assert sidecar_path(path).exists()
        bridge.refreshModels()
        assert _says_verified(view) == []


@pytest.mark.usefixtures("qapp")
def test_config_picker_controls_accessible(models_root: ModelsRoot) -> None:
    """Every action is a real button the keyboard reaches, seen inside the window.

    Mutation caught: an action built as a ``MouseArea`` on a ``Rectangle``;
    ``focusPolicy: Qt.NoFocus`` on an action; no scrolling to the focused one.
    """
    bridge = _five(models_root)
    with screen_view(bridge, "ConfigScreen.qml") as view:
        view.requestActivate()
        controls = [item for item in items_of(view) if item.objectName() in _ACTIONS + _FOLDER]
        _LOG.info("controls checked: %d", len(controls))
        assert len(controls) == 5 * len(_ACTIONS) + len(_FOLDER)
        for item in controls:
            assert item.inherits("QQuickAbstractButton"), item.objectName()
            policy = Qt.FocusPolicy(cast("int", item.property("focusPolicy")))
            assert policy & Qt.FocusPolicy.TabFocus, item.objectName()
        mice = [
            item
            for row in _rows(view).values()
            for item in items_of(view, row)
            if item.inherits("QQuickMouseArea")
        ]
        assert mice == []

        wanted = [item for item in controls if item.isVisible()]
        reached: list[QQuickItem] = []
        for _ in range(4 * len(wanted)):
            QTest.keyClick(view, Qt.Key.Key_Tab)
            item = _focused(view)
            reached.append(item)
            assert _in_window(item), item.objectName()
        _LOG.info("Tab: %s", [item.objectName() for item in reached])
        assert [item.objectName() for item in wanted if item not in reached] == []

        _ = _tab_until(view, "modelRowRemove")
        QTest.keyClick(view, Qt.Key.Key_Space)
        assert _asking(view)
        seen = {_focused(view).objectName()}
        for _ in range(4):
            QTest.keyClick(view, Qt.Key.Key_Tab)
            seen.add(_focused(view).objectName())
        _LOG.info("dialog buttons reached: %d", len(seen))
        assert seen == {"removeModelConfirm", "removeModelCancel"}
        _ = _tab_until(view, "removeModelCancel")
        QTest.keyClick(view, Qt.Key.Key_Space)
        wait_until(lambda: not _asking(view), "closed")
        assert (models_root.path / f"{_B}.gguf").exists()


@pytest.mark.usefixtures("qapp")
def test_config_picker_fits(models_root: ModelsRoot) -> None:
    """Five rows and a name of 120 characters fit the smallest window, or scroll in it."""
    bridge = _five(models_root)
    rows = bridge._models.rows
    bridge._models.rows = [dataclasses.replace(row, name="unbroken" * 15) for row in rows]
    with screen_view(bridge, "ConfigScreen.qml") as view:
        assert len(_rows(view)) == 5
        report = fit_report(view, _screen(view))
        assert report.controls > 0
        assert report.offenders == ()
        wide = [
            item.objectName()
            for item in items_of(view, _screen(view))
            if item.isVisible()
            and item.mapRectToScene(QRectF(0, 0, item.width(), item.height())).right()
            > view.width()
        ]
        assert wide == []


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("case", "status", "offers"),
    [
        ("missing", "NOT DOWNLOADED", {"Download": "Download"}),
        ("partial", "PARTIAL", {"Download": "Resume"}),
        ("damaged", "DAMAGED", {"Download": "Repair", "Remove": "Remove"}),
        ("damaged retired", "DAMAGED", {"Remove": "Remove"}),
        ("damaged active", "DAMAGED", {}),
        ("active not loaded", "VERIFIED", {"Select": "Select"}),
    ],
)
def test_row_actions_follow_the_file(
    models_root: ModelsRoot, case: str, status: str, offers: dict[str, str]
) -> None:
    """A row offers what its file's state allows, and never loads a file known to be damaged.

    Mutation caught: Select on a damaged row; Repair on a retired one; Select
    missing from the chosen model when nothing is loaded.
    """
    first, entry = model_entry(_A), model_entry(_B, retired="retired" in case, seed=1)
    models_root.use_catalog(first, entry)
    _ = seed_models(models_root, verified=[first])
    factory = FakeFactory()
    if case == "partial":
        _ = models_root.write_partial(entry, 100)
    elif "damaged" in case:
        # Only the last byte is wrong, so the header still reads as a usable model.
        path = models_root.write_unchecked(entry)
        data = path.read_bytes()
        _ = path.write_bytes(data[:-1] + bytes([data[-1] ^ 0xFF]))
        assert verify(entry, path, models_root.path) == "damaged"
    elif "active" in case:
        _ = models_root.write_verified(entry)
        factory.error = RuntimeError("no")
    _save_active(_B if "active" in case else _A)
    bridge = make_bridge(factory)
    with screen_view(bridge, "ConfigScreen.qml") as view:
        row = _rows(view)[_B]
        assert _text(row, "modelRowStatus") == status
        assert _offers(row) == offers
        assert _text(row, "modelRowActive") == ("NOT LOADED" if "active" in case else None)


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("file", ["absent", "partial", "damaged"])
@pytest.mark.parametrize("active", [True, False])
def test_config_without_an_engine_offers_no_download(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, file: str, *, active: bool
) -> None:
    """No model could run, so neither a row nor the card above offers to fetch one.

    Mutation caught: a row's Download, Resume or Repair, or the card's greyed
    Resume, left where the click is refused.
    """
    first, entry = model_entry(_A), model_entry(_B, seed=1)
    models_root.use_catalog(first, entry)
    _ = seed_models(models_root, verified=[first])
    if file == "partial":
        _ = models_root.write_partial(entry, 100)
    if file == "damaged":
        _ = models_root.write_damaged(entry)
    _save_active(_B if active else _A)
    monkeypatch.setattr(native, "select_native", _no_engine)
    bridge = ConsoleBridge(
        summarizer_factory=FakeFactory(), synchronous=True, hardware_probe=_REAL_PROBE
    )
    bridge.start_up()
    with screen_view(bridge, "ConfigScreen.qml") as view:
        row = _rows(view)[_B]
        offers, note = _offers(row), _text(row, "modelRowDownloadNote")
        card = _named(_screen(view), "configModelAction")
        action = cast("str", card.property("text")) if card.isVisible() else ""
        about = cast("str", _named(_screen(view), "configModelNote").property("text"))
    _LOG.info("%s, active %s: row %s, card %r %r", file, active, offers, action, about)
    assert "Download" not in offers
    assert note is None
    assert action in {"", "Verify"}
    assert about == ""


@pytest.mark.usefixtures("qapp")
def test_a_file_that_cannot_be_used_says_so_and_why(models_root: ModelsRoot) -> None:
    """In the list and on the card: no word of an import, a test or memory, but the reason.

    Mutation caught: the label of a usable file in either place, or its colour;
    the memory line kept.
    """
    path = models_root.path / "broken.gguf"
    _ = seed_models(models_root, local=["notes-model.gguf"], refused=[path.name])
    _save_active(str(path.absolute()))
    with screen_view(make_bridge(FakeFactory()), "ConfigScreen.qml") as view:
        row, usable = (_rows(view)[name] for name in (path.name, "notes-model.gguf"))
        card = _named(_screen(view), "configModelStatus")
        said = [_text(row, "modelRowStatus"), cast("str", card.property("text"))]
        why, memory = _text(row, "modelRowReason"), _text(row, "modelRowRequirement")
        colours = [
            cast("QColor", item.property("color")).name()
            for item in (card, *(_named(r, "modelRowStatus") for r in (row, usable)))
        ]
        words = " ".join(shown_texts(view)).lower()
    _LOG.info("row and card: %s, why: %s, colours: %s", said, why, colours)
    assert said == ["CANNOT BE USED", "● CANNOT BE USED"]
    assert why is not None
    assert why.startswith("broken.gguf is not a GGUF model file.")
    assert memory is None
    assert colours[0] == colours[1] != colours[2]
    assert words.count("not tested") == 1


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("vram", [None, 6.0])
def test_requirement_names_the_machine(models_root: ModelsRoot, vram: float | None) -> None:
    """A catalog row compares its need with this machine; what was not read says so.

    Mutation caught: ``-1`` shown as a size; the graphics half left out.
    """
    entry = dataclasses.replace(model_entry(_A), min_ram_gb=12.0, min_vram_gb=vram)
    models_root.use_catalog(entry, model_entry(_B, seed=1))
    _ = seed_models(models_root, verified=[entry], local=["notes-model.gguf"])
    bridge = make_bridge(FakeFactory(), report=fake_report(16 * 2**30))
    with screen_view(bridge, "ConfigScreen.qml") as view:
        rows = _rows(view)
        read = _text(rows[_A], "modelRowRequirement")
        assert (
            _text(rows["notes-model.gguf"], "modelRowRequirement") == "Memory requirement not rated"
        )
        bridge._report = None
        bridge._publish_models()
        unread = _text(_rows(view)[_A], "modelRowRequirement")

    graphics = " · 6 GB graphics memory · this PC: not detected" if vram else ""
    assert read == "Needs 12 GB RAM · this PC: 16 GB" + graphics
    assert unread == "Needs 12 GB RAM · this PC: not detected" + graphics


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_select_is_not_offered_for_a_model_in_use(models_root: ModelsRoot) -> None:
    """The model loaded, the one waiting and the one building offer no Select; others do.

    Mutation caught: a row that looks only at the active model; a waiting load
    that tells no screen.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = _started(factory)

    def shown(view: QQuickView) -> dict[str, tuple[bool, str | None]]:
        rows = _rows(view)
        return {
            key: ("Select" in _offers(row), _text(row, "modelRowActive"))
            for key, row in rows.items()
        }

    with screen_view(bridge, "ConfigScreen.qml") as view:
        let_go = _hold_summary(bridge, factory)
        gate = factory.gates[_B] = threading.Event()
        bridge.selectModel(_B)
        waiting = shown(view)
        let_go.set()
        wait_until(lambda: factory.builds == [_A, _B], "building")
        building = shown(view)
        gate.set()
        _settle(bridge)
        loaded = shown(view)

    assert waiting == {_A: (False, "IN USE"), _B: (False, "LOADING…"), _C: (True, None)}
    assert building == {_A: (True, "NOT LOADED"), _B: (False, "LOADING…"), _C: (True, None)}
    assert loaded == {_A: (True, None), _B: (False, "IN USE"), _C: (True, None)}


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("use", ["download", "verify", "load"])
def test_folder_buttons_wait_for_a_job_or_a_load(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, use: str
) -> None:
    """While a change of folder would be refused its buttons are off, and the screen says why.

    A row's Download is off while a job runs, and the job's model keeps its
    file. Mutation caught: a button left on during any of the three.
    """
    entries = _three(models_root)
    new = _other(models_root, tmp_path)
    _save_folder(models_root.path)
    models_root.file(entries[_C]).unlink()
    factory = GatedFactory()
    bridge = _started(factory)
    release = threading.Event()
    lines = _warnings(monkeypatch)

    def state(view: QQuickView) -> tuple[list[bool], bool]:
        note = cast("str", _named(_screen(view), "modelsFolderNote").property("text"))
        buttons = [_named(_screen(view), name).isEnabled() for name in _FOLDER]
        return buttons, "once the model has finished" in note

    with screen_view(bridge, "ConfigScreen.qml") as view:
        before = state(view)
        if use == "load":
            factory.gates[_B] = release
            bridge.selectModel(_B)
            wait_until(lambda: factory.builds == [_A, _B], "building")
        elif use == "verify":

            def held(*_args: object, **_kwargs: object) -> str:
                assert release.wait(WAIT_S)
                return "verified"

            monkeypatch.setattr("docsummarizer.ui.bridge.verify", held)
            bridge.verifyModel()
        else:

            def transfer() -> Path:
                assert release.wait(WAIT_S)
                return models_root.write_verified(entries[_C])

            _on_download(monkeypatch, transfer)
            bridge.beginDownload(_C)
        during = state(view)
        download = _named(_rows(view)[_C], "modelRowDownload").isEnabled()
        bridge.setModelsDir(str(new.path))
        release.set()
        wait_until(lambda: bridge._acq is None, "the job ended")
        _settle(bridge)
        after = state(view)

    assert before == after == ([True, True], False)
    assert during == ([False, False], True)
    assert download is (use == "load")
    assert lines == ["Models folder not changed: a model job or a load is running"]


@pytest.mark.usefixtures("qapp")
def test_default_folder_button_only_leaves_a_chosen_folder(
    models_root: ModelsRoot, tmp_path: Path
) -> None:
    """Going back to the default folder is offered only from another one, and gets there."""
    entry = model_entry(_A)
    models_root.use_catalog(entry)
    _ = seed_models(models_root, verified=[entry])
    new = _other(models_root, tmp_path, [entry])
    _save_folder(new.path)
    bridge = make_bridge(FakeFactory())
    with screen_view(bridge, "ConfigScreen.qml") as view:
        path = _named(_screen(view), "modelsFolderPath")
        button = _named(_screen(view), "modelsFolderDefault")
        chosen = (path.property("text"), button.isVisible())
        _click(button)
        default = (path.property("text"), button.isVisible())

    assert chosen == (str(new.path), True)
    assert default == (str(models_root.path), False)
    assert load_settings().models_dir is None


@pytest.mark.usefixtures("qapp")
def test_focus_survives_a_new_list(models_root: ModelsRoot) -> None:
    """A rebuilt list gives the keyboard back to the same model, else to a control that stays.

    Mutation caught: focus left on a button that is gone, which drops the
    keyboard user back at the top of the window.
    """
    bridge = _five(models_root)
    with screen_view(bridge, "ConfigScreen.qml") as view:
        view.requestActivate()
        held = _named(_rows(view)["notes-model.gguf"], "modelRowRemove")
        held.forceActiveFocus(Qt.FocusReason.TabFocusReason)

        bridge._models.last_errors[_B] = "x"
        bridge._publish_models()
        same = _focused(view)
        inside = same in list(items_of(view, _rows(view)["notes-model.gguf"]))
        kept = (same.objectName(), inside, same.property("visualFocus"))
        bridge._models.rows = bridge._models.rows[:2]
        bridge._publish_models()
        gone = _focused(view).objectName()

    assert kept == ("modelRowSelect", True, True)
    assert gone == "modelsFolderChoose"


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("start", "end", "focused"),
    [
        ((0, 1, 2, 3, 4), (0, 1, 2, 3), "modelRowRemove"),
        ((0, 1, 2, 3, 4), (0,), "modelsFolderChoose"),
        ((0, 3), (0, 1, 2, 3, 4), "modelRowRemove"),
    ],
    ids=["shorter", "row gone", "longer"],
)
def test_a_new_list_keeps_the_focus_in_sight(
    models_root: ModelsRoot, start: tuple[int, ...], end: tuple[int, ...], focused: str
) -> None:
    """The control that gets the keyboard back is inside the window once the new rows are laid out.

    Mutation caught: scrolling at once, by the one height all new rows read
    until the next frame.
    """
    bridge = _five(models_root)
    rows = bridge._models.rows
    bridge._models.rows = [rows[index] for index in start]
    bridge._publish_models()
    with screen_view(bridge, "ConfigScreen.qml") as view:
        view.resize(view.width(), _SHORT_WINDOW)
        wait_until(lambda: _screen(view).height() == view.height(), "resized")
        view.requestActivate()
        held = _named(_rows(view)["broken.gguf"], "modelRowRemove")
        held.forceActiveFocus(Qt.FocusReason.TabFocusReason)
        assert _in_window(held)

        bridge._models.rows = [rows[index] for index in end]
        bridge._publish_models()
        assert len(_rows(view)) == len(end)  # laid out: every place read from here on is real
        assert _focused(view).objectName() == focused
        wait_until(lambda: _in_window(_focused(view)), f"scrolled to {focused}")


@pytest.mark.usefixtures("qapp")
def test_a_new_list_leaves_a_control_in_sight_where_it_is(models_root: ModelsRoot) -> None:
    """A list that changes below the focused control does not scroll the window.

    Mutation caught: scrolling at once as well as after the layout, which ends
    with the control in sight but at another height.
    """
    bridge = _five(models_root)
    frames: list[None] = []
    with screen_view(bridge, "ConfigScreen.qml") as view:
        view.resize(view.width(), _SHORT_WINDOW)
        wait_until(lambda: _screen(view).height() == view.height(), "resized")
        view.requestActivate()
        for key in ("notes-model.gguf", "broken.gguf"):  # up from below: not at the window's edge
            _named(_rows(view)[key], "modelRowRemove").forceActiveFocus()
        before = _focused(view).mapToScene(QPointF(0, 0)).y()

        _ = view.afterAnimating.connect(lambda: frames.append(None))
        bridge._models.rows = bridge._models.rows[:-1]
        bridge._publish_models()
        wait_until(lambda: bool(frames), "drawn")
        assert list(_rows(view))[-1] == "broken.gguf"
        after = _focused(view).mapToScene(QPointF(0, 0)).y()

    assert after == before


@pytest.mark.usefixtures("qapp")
def test_the_screen_lists_the_folder_as_it_opens(models_root: ModelsRoot) -> None:
    """A file added while another screen was open is listed when Config opens."""
    bridge = _five(models_root)
    with screen_view(bridge, "ConfigScreen.qml") as view:
        _screen(view).setVisible(False)
        _ = seed_models(models_root, local=["late.gguf"])
        _screen(view).setVisible(True)
        assert "late.gguf" in _rows(view)


@pytest.mark.usefixtures("qapp")
def test_no_model_leaves_no_gap(models_root: ModelsRoot) -> None:
    """With no model the facts lines say only what is known, and the top bar starts at the device.

    Mutation caught: `` · 0.0 GB · CTX 0`` under "No model selected"; the top
    bar's separator with nothing before it.
    """
    entry = model_entry(_A)
    models_root.use_catalog(entry)
    bridge = make_bridge(FakeFactory())
    with screen_view(bridge, "ConfigScreen.qml") as view:
        _click(_named(_screen(view), "performanceAdvanced"))
        config = shown_texts(view)
    with screen_view(bridge, "TopBar.qml") as view:
        empty = shown_texts(view)
        local = build_model_record(models_root.path / "notes-model.gguf", None)
        bridge._active = dataclasses.replace(local, name="long name " * 12)
        bridge._publish_active()
        name = _named(view.contentItem(), "topBarModel")
        view.resize(_WIDE_WINDOW, view.height())  # room for the whole name
        wait_until(lambda: _screen(view).width() == view.width(), "resized")
        _ = view.grabWindow()  # the bar's layout sets the name's width
        named = shown_texts(view)
        width = name.width()

    assert "No model selected" in config
    assert not [
        text for text in config if text.startswith(" ·") or "CTX" in text or "0.0 GB" in text
    ]
    assert [text for text in config if text.startswith("GPU LAYERS")]
    separators = [texts.count("   |   ") for texts in (empty, named)]
    assert separators == [1, 2]
    assert 0 < width <= 260


@pytest.fixture
def screen_reader() -> Iterator[None]:
    """Accessibility on: a control publishes what it is only while something listens."""
    QAccessible.setActive(True)
    yield
    QAccessible.setActive(False)


def _heard(
    accessible: QAccessibleInterface,
) -> Iterator[tuple[QAccessible.Role, str, str]]:
    """The role, name and description of all a screen reader finds on show from here down."""
    if accessible.state().invisible:
        return
    text = QAccessible.Text
    yield accessible.role(), accessible.text(text.Name), accessible.text(text.Description)
    for index in range(accessible.childCount()):
        yield from _heard(accessible.child(index))


def _heard_names(view: QQuickView) -> list[str]:
    return [name for _, name, _ in _heard(QAccessible.queryAccessibleInterface(view))]


@pytest.mark.usefixtures("qapp", "roomy_pool", "screen_reader")
@pytest.mark.parametrize("job", ["download", "import"])
def test_a_transfer_beside_a_loaded_model_is_cancelled_from_config(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, job: str
) -> None:
    """Config names the file on its way and stops it from the keyboard; the model stays loaded.

    No second file can be chosen meanwhile, and the screen says why. Mutation
    caught: no Cancel, or one that shows with nothing to cancel; a line that
    leaves the loaded model's name over another file's progress; the import
    button left on.
    """
    entries = _three(models_root)
    models_root.file(entries[_B]).unlink()
    source = tmp_path / "from-a-stick.gguf"
    _ = source.write_bytes(b"model")

    def transfer(
        *_args: object,
        on_progress: Callable[[TransferProgress], None],
        should_cancel: Callable[[], bool],
        **_options: object,
    ) -> Path:
        on_progress(TransferProgress(1_200_000_000, 2_500_000_000, 0.0, None))
        wait_until(should_cancel, "told to stop")
        raise AcquisitionCancelledError

    monkeypatch.setattr("docsummarizer.ui.bridge.download", transfer)
    monkeypatch.setattr("docsummarizer.ui.bridge.import_file", transfer)
    bridge = _started(GatedFactory())
    _settle(bridge)

    def state(view: QQuickView) -> tuple[bool, bool, str]:
        cancel, use = (_named(_screen(view), name) for name in ("configCancel", "configImport"))
        note = cast("str", _named(_screen(view), "configModelNote").property("text"))
        return cancel.isVisible(), use.isEnabled(), note

    with screen_view(bridge, "ConfigScreen.qml") as view:
        view.requestActivate()
        before = state(view)
        if job == "download":
            bridge.beginDownload(_B)
        else:
            bridge.importModelFile(QUrl.fromLocalFile(str(source)).toString())
        wait_until(
            lambda: cast("dict[str, float]", bridge.property("downloadInfo"))["bytesDone"] > 0,
            "under way",
        )
        during = state(view)
        status = cast("str", _named(_screen(view), "configModelStatus").property("text"))
        heard = _heard_names(view)
        _ = _tab_until(view, "configCancel")
        QTest.keyClick(view, Qt.Key.Key_Space)
        wait_until(lambda: bridge._acq is None, "cancelled")
        _settle(bridge)
        after = state(view)[:2]

    file = entries[_B].name if job == "download" else source.name
    doing, what = ("DOWNLOADING", "download") if job == "download" else ("COPYING", "copy")
    assert before == (False, True, "")
    assert during == (
        True,
        False,
        "Another model file can be used once the running download, copy or check has finished.",
    )
    assert status == f"● {doing} {file} · 1.2 of 2.5 GB"
    assert {status, during[2], f"Cancel the {what} of {file}"} <= set(heard)
    assert after == (False, True)
    assert bridge.property("modelState") == "ready"


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("active", [_A, None])
def test_the_card_names_the_file_its_line_is_about(
    models_root: ModelsRoot, active: str | None
) -> None:
    """A line about a model other than the one named above it says which; its own needs no name.

    Mutation caught: "VERIFYING…" under the loaded model's name while another
    file is read; a failure's own words, which may be about a chosen file, under a
    model's name.
    """
    bridge = _five(models_root)
    if active is None:
        bridge._active = None
        bridge._publish_active()
    states: tuple[DownloadState, ...] = (
        "missing",
        "partial",
        "verifying",
        "verified",
        "damaged",
        "failed",
    )
    said: dict[str, list[str]] = {_A: [], _B: []}
    with screen_view(bridge, "ConfigScreen.qml") as view:
        bridge._publish_models()
        for key, lines in said.items():
            for state in states:
                info = idle_download_info(
                    state=state, model_id=key, name=f"<{key}>", bytes_total=2e9
                )
                bridge._set_download_info(info)
                lines.append(
                    cast("str", _named(_screen(view), "configModelStatus").property("text"))
                )
            failed = idle_download_info(
                state="failed", model_id=key, name=f"<{key}>", bytes_total=2e9
            )
            failed["error"] = "No space."
            bridge._set_download_info(failed)
            lines.append(cast("str", _named(_screen(view), "configModelStatus").property("text")))

    _LOG.info("active %s: %s", active, said)
    assert [f"<{_B}>" in line for line in said[_B]] == [True] * 6 + [False]
    assert [f"<{_A}>" in line for line in said[_A]] == [active is None] * 6 + [False]
    assert said[_B][2] == f"● VERIFYING <{_B}>…"
    assert said[_B][-1] == "No space."


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("state", "focused"), [("downloading", "configCancel"), ("verifying", "languageBox")]
)
def test_a_row_gone_during_a_job_leaves_the_focus_on_a_control_that_works(
    models_root: ModelsRoot, state: DownloadState, focused: str
) -> None:
    """With the folder and the import buttons off, the keyboard goes to one that is on.

    Mutation caught: focus given to a button that is off, which takes none.
    """
    bridge = _five(models_root)
    with screen_view(bridge, "ConfigScreen.qml") as view:
        view.requestActivate()
        held = _named(_rows(view)["notes-model.gguf"], "modelRowRemove")
        held.forceActiveFocus(Qt.FocusReason.TabFocusReason)
        info = idle_download_info(state=state, model_id=_B, name=_B, bytes_total=2e9)
        bridge._set_download_info(info)
        bridge._models.rows = bridge._models.rows[:2]
        bridge._publish_models()
        assert _focused(view).objectName() == focused


def _set_state(bridge: ConsoleBridge, state: DownloadState) -> None:
    """Say the second model's file is in ``state``, and let the screen follow."""
    info = idle_download_info(state=state, model_id=_B, name=_B, bytes_total=2e9)
    bridge._set_download_info(info)
    QCoreApplication.processEvents()


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("hand", ["key", "mouse"])
@pytest.mark.parametrize(
    ("starter", "rest", "job"),
    [
        ("configImport", "missing", "importing"),
        ("configModelAction", "partial", "downloading"),
        ("modelRowDownload", "missing", "downloading"),
    ],
)
def test_the_keyboard_goes_to_cancel_and_back(
    models_root: ModelsRoot, starter: str, rest: DownloadState, job: DownloadState, hand: str
) -> None:
    """A transfer's start gives the keyboard to Cancel, its end to the import button.

    After a click it stays put, as Space would then cancel what the mouse started.
    Mutation caught: the keyboard left on no control, or on the hidden Cancel; a
    file still checked after its copy, which keeps the import button off a while,
    taken for the end; Cancel given the keyboard whoever started the transfer.
    """
    bridge = _five(models_root)
    (models_root.path / f"{_B}.gguf").unlink()
    bridge.refreshModels()
    places: list[tuple[str, bool]] = []

    def note(view: QQuickView) -> None:
        held = _focused(view)
        places.append((held.objectName(), held.property("visualFocus") is True))

    with screen_view(bridge, "ConfigScreen.qml") as view:
        view.requestActivate()
        _set_state(bridge, rest)
        button = _tab_until(view, starter)
        if hand == "mouse":
            # Let go beside it: a click would open the dialog, or start a real job.
            middle = button.mapToScene(button.boundingRect().center()).toPoint()
            left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
            QTest.mousePress(view, left, none, middle)
            QTest.mouseRelease(view, left, none, QPoint(2, 2))
        _set_state(bridge, job)
        note(view)
        _set_state(bridge, "verifying")
        _set_state(bridge, "verified")
        note(view)
    _LOG.info("%s by %s: %s", starter, hand, places)
    if hand == "key":
        assert places == [("configCancel", True), ("configImport", True)]
    else:
        assert "configCancel" not in {name for name, _ in places}


@pytest.mark.usefixtures("qapp")
def test_a_transfer_takes_no_keyboard_from_elsewhere(models_root: ModelsRoot) -> None:
    """Mutation caught: Cancel, or the import button, given the keyboard whoever has it."""
    bridge = _five(models_root)
    with screen_view(bridge, "ConfigScreen.qml") as view:
        view.requestActivate()
        _ = _tab_until(view, "configImport")
        _ = _tab_until(view, "languageBox")
        places: list[str] = []
        states: tuple[DownloadState, ...] = ("importing", "verified")
        for state in states:
            _set_state(bridge, state)
            places.append(_focused(view).objectName())
    assert places == ["languageBox", "languageBox"]


@pytest.mark.usefixtures("qapp", "screen_reader")
def test_a_screen_reader_gets_all_of_config(models_root: ModelsRoot) -> None:
    """Every text on the screen is read out, the reasons and notes among them.

    Mutation caught: a text with no accessible role, which no screen reader
    finds; appearance's three choices with no word of what they choose.
    """
    bridge = _five(models_root)
    (models_root.path / f"{_B}.gguf").unlink()
    bridge.refreshModels()
    bridge._models.last_errors[_OLD] = "It did not load."
    bridge._publish_models()
    with screen_view(bridge, "ConfigScreen.qml") as view:
        _click(_named(_screen(view), "performanceAdvanced"))
        _ = view.grabWindow()
        # A button's own words are its name's business, checked elsewhere.
        in_buttons = {
            text
            for item in items_of(view)
            if item.inherits("QQuickAbstractButton") and item.isVisible()
            for text in shown_texts(view, item)
        }
        shown = {
            cast("str", item.property("text"))
            for item in items_of(view)
            if item.inherits("QQuickText") and item.isVisible()
        }
        heard = _heard_names(view)
        path = cast("str", bridge.property("modelsDir"))

    _LOG.info("%d texts shown, %d names heard", len(shown), len(heard))
    wanted = shown - in_buttons
    assert {path, "It did not load.", "CANNOT BE USED"} <= wanted
    assert [text for text in wanted if text.startswith("Downloads ")]
    # The badge is there all the time, but drawn only just after a save.
    assert wanted - set(heard) == {"SAVED TO DISK"}
    assert "Appearance" in heard


@pytest.mark.usefixtures("qapp", "screen_reader")
def test_the_remove_dialog_is_read_out_with_the_size_and_the_path(
    models_root: ModelsRoot,
) -> None:
    """What the delete takes is read out as a line of its own and with the Delete button.

    Mutation caught: a dialog whose buttons are all a screen reader hears of it.
    """
    bridge = _five(models_root)
    with screen_view(bridge, "ConfigScreen.qml") as view:
        view.requestActivate()
        _click(_named(_rows(view)["broken.gguf"], "modelRowRemove"))
        wait_until(lambda: _asking(view, "opened"), "open")
        found = list(_heard(QAccessible.queryAccessibleInterface(view)))

    detail = f"0.0 MB at {models_root.path / 'broken.gguf'} is deleted from this computer."
    assert (QAccessible.Role.Button, "Delete broken", detail) in found
    assert (QAccessible.Role.StaticText, detail, "") in found


@pytest.mark.skipif(sys.platform == "win32", reason="making a link needs a privilege there")
@pytest.mark.usefixtures("qapp")
def test_the_remove_dialog_of_a_link_says_that_the_model_stays(
    models_root: ModelsRoot, tmp_path: Path
) -> None:
    """Removing a link frees no space and deletes no model; a file beside it is still deleted.

    Mutation caught: the size of a file nobody touches, "deleted from this computer".
    """
    bridge = _five(models_root)
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    target = (models_root.path / "notes-model.gguf").rename(folder / "target.gguf")
    link = models_root.path / "linked.gguf"
    link.symlink_to(target)
    bridge.refreshModels()
    said: dict[str, str] = {}
    for name in (link.name, "broken.gguf"):
        with screen_view(bridge, "ConfigScreen.qml") as view:
            view.requestActivate()
            _click(_named(_rows(view)[name], "modelRowRemove"))
            wait_until(functools.partial(_asking, view, "opened"), "open")
            dialog = view.rootObject().findChild(QObject, "removeModelDialog")
            assert dialog is not None
            said[name] = cast("str", dialog.property("consequence"))

    stays = "The model file it points to stays."
    assert said[link.name] == f"Only the link at {link} is removed. {stays}"
    assert said["broken.gguf"].endswith(" is deleted from this computer.")


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_failed_repair_leaves_repair_on_the_card(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The active model's file is still damaged, so its one Repair stays, banner or no banner.

    Mutation caught: a failed job that takes the card's action away, or a card
    that no longer says why the last Repair failed.
    """
    entries = _three(models_root)
    calls: list[None] = []
    error = AcquisitionError("network")

    def unreachable() -> Path:
        calls.append(None)
        raise error

    def failed(times: int) -> bool:
        return len(calls) == times and bridge._acq is None

    _on_download(monkeypatch, unreachable)
    bridge = _started(GatedFactory())
    _settle(bridge)
    _ = models_root.write_damaged(entries[_A], smaller=False)
    bridge.verifyModel()
    wait_until(lambda: bridge._acq is None, "checked")
    _settle(bridge)
    offered: list[tuple[str, bool]] = []
    with screen_view(bridge, "ConfigScreen.qml") as view:
        for tries in (1, 2):
            action = _named(_screen(view), "configModelAction")
            offered.append((cast("str", action.property("text")), action.isVisible()))
            _click(action)
            wait_until(functools.partial(failed, tries), "failed")
            _settle(bridge)
            bridge.dismissIssue()
        said = cast("str", _named(_screen(view), "configModelStatus").property("text"))

    assert offered == [("Repair", True)] * 2
    assert said.startswith("● DAMAGED · Could not reach the download server")
