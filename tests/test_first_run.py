# SPDX-License-Identifier: MIT
"""The first run: when the panel shows, the model it recommends, and what it offers.

The bridge reads the machine once at start-up, picks the catalog model it
fits, and only then checks the model, so the first download map already
names the pick. The panel offers, in every download state, a way forward and
a way out: a failed download keeps Retry, a model file and Not now, and names
the exact file so it can be fetched another way.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import logging
import re
import socket
import threading
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEventLoop, QRectF, Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtQuick import QQuickItem, QQuickView, QQuickWindow
from PySide6.QtTest import QTest

from docsummarizer import acquisition, hardware
from docsummarizer.acquisition import AcquisitionError
from docsummarizer.settings import load_settings, save_settings
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.app import create_engine
from docsummarizer.ui.bridge import ConsoleBridge
from tests.acquisition_fakes import FakeHub, count_connections
from tests.acquisition_support import (
    ModelsRoot,
    fake_report,
    items_of,
    make_bridge,
    model_bytes,
    model_entry,
    screen_view,
    shown_texts,
)
from tests.qml_fit import fit_report
from tests.test_bridge_acquisition import (
    _STATUS_CASES,
    _fail,
    _info,
    _loaded_key,
    _settle,
    _stub_download,
)
from tests.test_load_entry import _Factory

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from docsummarizer.acquisition import DownloadInfo, ErrorKind, TransferProgress
    from docsummarizer.model_manager import ModelConfig

_LOG = logging.getLogger(__name__)

_GIB = 2**30
# A stalled job's whole allowance; a passing run never waits on it.
_WAIT_S = 60.0


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _tiers() -> tuple[ModelConfig, ...]:
    """A standard, a light, a graphics-card tier and a retired one that would fit anything."""
    return (
        dataclasses.replace(model_entry("T-S", seed=0), min_ram_gb=14.0),
        dataclasses.replace(model_entry("T-L", seed=1), min_ram_gb=7.0),
        dataclasses.replace(model_entry("T-G", seed=2), min_ram_gb=14.0, min_vram_gb=6.0),
        dataclasses.replace(model_entry("T-R", retired=True, seed=3), min_ram_gb=1.0),
    )


def _card() -> hardware.GpuDevice:
    """A discrete card with 8 GiB, nearly all of it taken: totals decide, never free memory."""
    return hardware.GpuDevice(
        index=0,
        name="Vulkan0",
        description="Example Graphics 8G",
        kind=hardware.KIND_DISCRETE,
        vram_total=8 * _GIB,
        vram_free=1 * _GIB,
        device_id=None,
    )


def _first_run(bridge: ConsoleBridge) -> dict[str, object]:
    return cast("dict[str, object]", bridge.property("firstRun"))


def _suspended(_bridge: ConsoleBridge) -> bool:
    """A crash inside a graphics-card call turned the card off for this version."""
    return True


def _save_setting(field: str, value: str) -> None:
    settings = load_settings()
    setattr(settings, field, value)
    assert save_settings(settings, field)


@dataclasses.dataclass(frozen=True)
class _TierCase:
    """One machine and what stands in the graphics card's way, and the pick that must follow."""

    ram_gib: float
    gpu: bool
    lib_set: str
    blocker: str
    pick: str
    below: bool


_TIER_CASES = {
    "largest-that-fits": _TierCase(
        16.0, gpu=False, lib_set="cpu", blocker="", pick="T-S", below=False
    ),
    "below-every-tier": _TierCase(
        4.0, gpu=False, lib_set="cpu", blocker="", pick="T-L", below=True
    ),
    "graphics-card": _TierCase(
        16.0, gpu=True, lib_set="vulkan", blocker="", pick="T-G", below=False
    ),
    "graphics-off": _TierCase(
        16.0, gpu=True, lib_set="vulkan", blocker="off", pick="T-S", below=False
    ),
    "guard-suspended": _TierCase(
        16.0, gpu=True, lib_set="vulkan", blocker="guard", pick="T-S", below=False
    ),
    "processor-runtime": _TierCase(
        16.0, gpu=True, lib_set="cpu", blocker="runtime", pick="T-S", below=False
    ),
}


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("case", _TIER_CASES.values(), ids=_TIER_CASES.keys())
def test_recommend_tier_through_first_run(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, case: _TierCase
) -> None:
    """The start-up report picks the model: RAM first, a graphics card only when nothing blocks it.

    Below every tier the smallest is offered and says so; the retired tier
    fits every machine and is never offered. Each blocker alone keeps the
    graphics-card tier out and names no card. Mutations caught: the crash
    guard's suspension ignored (the suspended case picks ``T-G``); the pick
    made after the model check (the map keeps naming the default).
    """
    models_root.use_catalog(*_tiers())
    if case.blocker == "off":
        _save_setting("gpu_mode", "off")
    if case.blocker == "guard":
        monkeypatch.setattr(ConsoleBridge, "_guard_suspended", _suspended)
    gpus = (_card(),) if case.gpu else ()
    report = fake_report(int(case.ram_gib * _GIB), gpus=gpus, lib_set=case.lib_set)

    bridge = make_bridge(_Factory(), report=report)

    first_run = _first_run(bridge)
    _LOG.info("blocker %r: tier %r, map %r", case.blocker, bridge._tier, first_run)
    assert bridge._tier is not None
    assert (bridge._tier.entry_id, bridge._tier.below_minimum) == (case.pick, case.below)
    assert first_run == {
        "visible": True,
        "recommendedId": case.pick,
        "device": "Example Graphics 8G" if case.pick == "T-G" else "",
        "ramTotalBytes": float(report.ram_total),
        "belowMinimum": case.below,
    }
    assert _info(bridge)["modelId"] == case.pick


@pytest.mark.usefixtures("qapp")
def test_first_run_map_empty_until_the_report() -> None:
    """Before the machine is read the map recommends nothing and stays hidden."""
    bridge = ConsoleBridge(summarizer_factory=_Factory(), synchronous=True)

    assert _first_run(bridge) == {
        "visible": False,
        "recommendedId": "",
        "device": "",
        "ramTotalBytes": 0.0,
        "belowMinimum": False,
    }


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("stored", [True, False], ids=["missing-saved-model", "present-file"])
def test_missing_active_model_never_shows_first_run(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, *, stored: bool
) -> None:
    """A saved model whose file is gone, or any file present, is not a first launch.

    The saved model missing beside another present model: nothing loads, no
    socket opens. No saved model and a present file whose load fails: the
    folder is not empty, so the panel stays hidden. Mutation caught: the
    nothing-present condition dropped (the second case shows the panel).
    """
    standard, light = _tiers()[:2]
    models_root.use_catalog(standard, light)
    _ = models_root.write_verified(light)
    factory = _Factory()
    if stored:
        _save_setting("active_model", standard.id)
    else:
        factory.error = RuntimeError("the load fails")
    connections = count_connections(monkeypatch)

    bridge = make_bridge(factory)

    first_run = _first_run(bridge)
    _LOG.info("stored %s: map %r, builds %d", stored, first_run, factory.builds)
    assert first_run["visible"] is False
    assert factory.builds == (0 if stored else 1)
    assert _loaded_key(bridge) is None
    assert connections == []


def _gated_download(
    monkeypatch: pytest.MonkeyPatch, release: threading.Event, started: threading.Event
) -> None:
    """A transfer that writes its model's pinned bytes once ``release`` is set."""

    def download(
        entry: ModelConfig,
        models_dir: Path,
        *,
        on_progress: Callable[[TransferProgress], None],
        should_cancel: Callable[[], bool],
    ) -> Path:
        del on_progress, should_cancel
        started.set()
        _ = release.wait(_WAIT_S)
        path = models_dir / entry.filename
        _ = path.write_bytes(model_bytes(seed=1))  # the light tier's pinned bytes
        return path

    monkeypatch.setattr(bridge_mod, "download", download)


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("ending", ["dismissed", "downloaded"])
def test_first_run_visibility_rules(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """An empty folder shows the panel; Not now or a finished download hides it.

    The first map published already names the pick, here the light tier on
    an 8 GiB machine, not the catalog's default. Not now leaves the running
    download alone. A finished download hides the panel even when its load
    fails. Mutation caught: the finished download left showing the panel.
    """
    models_root.use_catalog(*_tiers()[:2])
    factory = _Factory()
    if ending == "downloaded":
        factory.error = RuntimeError("the load fails")
    bridge = ConsoleBridge(
        summarizer_factory=factory,
        synchronous=False,
        hardware_probe=lambda: fake_report(8 * _GIB),
    )
    published: list[object] = []
    _ = bridge.downloadChanged.connect(lambda: published.append(_info(bridge)["modelId"]))
    changes: list[bool] = []
    _ = bridge.firstRunChanged.connect(
        lambda: changes.append(cast("bool", _first_run(bridge)["visible"]))
    )
    bridge.start_up()
    _settle(bridge, lambda: _info(bridge)["state"] == "missing")
    assert bridge._tier is not None
    assert (published[0], bridge._tier.entry_id) == ("T-L", "T-L")
    assert _first_run(bridge)["visible"] is True
    release, started = threading.Event(), threading.Event()
    _gated_download(monkeypatch, release, started)

    bridge.beginDownload("")
    job = bridge._acq
    try:
        assert started.wait(_WAIT_S)
        if ending == "dismissed":
            bridge.dismissFirstRun()
        during = (_first_run(bridge)["visible"], job is not None and not job.cancel.is_set())
    finally:
        release.set()
    if ending == "dismissed":
        _settle(bridge, lambda: _loaded_key(bridge) is not None)
    else:
        _settle(bridge, lambda: bridge.load_error is not None)

    _LOG.info("%s: during %s, changes %s, map %r", ending, during, changes, _first_run(bridge))
    assert during == (ending != "dismissed", True)
    assert _first_run(bridge)["visible"] is False
    assert changes[-1] is False
    if ending == "dismissed":
        assert _loaded_key(bridge) == "T-L"
    else:
        assert (factory.builds, _loaded_key(bridge)) == (1, None)


# -- the panel (QML) ------------------------------------------------------- #

_QML_DIR = Path(__file__).resolve().parents[1] / "src" / "docsummarizer" / "ui" / "qml"
# The smallest window the panel must fit or scroll in.
_WIDTH, _HEIGHT = 1000, 520
# How long one event-loop turn may run while a condition is awaited, and how many turns.
_TURN_MS = 10
_MAX_TURNS = 3000
# The Tab presses a walk may take before it must have come round.
_MAX_TABS = 40
# A model bigger than a 32-bit int can count.
_BIG_BYTES = 2_497_281_120
_URL = "https://hub.example.test/owner/model/resolve/main/model.gguf"
_SHA = "ab" * 32
# The panel's own wait for the machine's pick, and one a test outlasts.
_HOLD_MS = 3000
_SHORT_HOLD_MS = 50


def _spin(ms: int = _TURN_MS) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    _ = loop.exec()


def _until(done: Callable[[], bool], what: str) -> None:
    """Run the event loop until ``done()``; fail naming ``what`` if it never is."""
    for _ in range(_MAX_TURNS):
        QCoreApplication.processEvents()
        if done():
            return
        _spin()
    pytest.fail(f"never {what}")


@contextlib.contextmanager
def _main_window(bridge: ConsoleBridge) -> Generator[QQuickWindow, None, None]:
    """The production window around ``bridge``; the engine goes while the bridge lives.

    Yields:
        The shown window.
    """
    app = QGuiApplication.instance()
    assert isinstance(app, QGuiApplication)
    engine, _ = create_engine(app, bridge=bridge)
    try:
        window = engine.rootObjects()[0]
        assert isinstance(window, QQuickWindow)
        _spin()
        yield window
    finally:
        shiboken6.delete(engine)


@contextlib.contextmanager
def _panel_view(bridge: ConsoleBridge) -> Generator[QQuickView, None, None]:
    """The first-run overlay alone, shown, in the smallest window.

    Yields:
        The shown view.
    """
    with screen_view(bridge, "FirstRunOverlay.qml") as view:
        yield view


def _item(window: QQuickWindow, name: str, root: QQuickItem | None = None) -> QQuickItem:
    """The item named ``name`` under ``root``; of the panel's and the strip's, the one on show."""
    found = [item for item in items_of(window, root) if item.objectName() == name]
    if len(found) > 1:
        found = [item for item in found if item.isVisible()]
    (item,) = found
    return item


def _offered(window: QQuickWindow, root: QQuickItem | None = None) -> set[str]:
    """The actions and fields on show under ``root``."""
    return {
        item.objectName()
        for item in items_of(window, root)
        if item.objectName().startswith("acq") and item.isVisible()
    }


def _click(window: QQuickWindow, button: QQuickItem) -> bool:
    """Press Space on ``button`` as the keyboard does; a disabled one takes no focus.

    Returns:
        Whether the button took focus, so the press reached it.
    """
    button.forceActiveFocus(Qt.FocusReason.TabFocusReason)
    if window.activeFocusItem() != button:
        return False
    QTest.keyClick(window, Qt.Key.Key_Space)
    return True


def _seed(bridge: ConsoleBridge, **fields: object) -> None:
    """Publish a download map with ``fields`` changed, as a running job would."""
    merged = cast("object", {**bridge._download_info, **fields})
    bridge._download_info = cast("DownloadInfo", merged)
    bridge.downloadChanged.emit()
    _spin(50)


# The download map each panel state is seeded with.
_STATE_FIELDS: dict[str, dict[str, object]] = {
    "missing": {},
    "partial": {"bytesDone": 1.2e9},
    "downloading": {"bytesDone": 1.0e9, "rate": 5e6, "etaSeconds": 300.0},
    "failed": {"errorKind": "network", "error": "The download failed.", "url": _URL},
    "verifying": {},
}
# What each state offers (the panel's table): its actions, and the file's facts on failure.
_PANEL_ROWS: dict[str, set[str]] = {
    "missing": {"acqDownload", "acqUseFile", "acqNotNow"},
    "partial": {"acqResume", "acqDeletePartial", "acqUseFile", "acqNotNow"},
    "downloading": {"acqCancel", "acqContinue"},
    "failed": {"acqRetry", "acqUseFile", "acqNotNow", "acqUrl", "acqSize", "acqSha256"},
    "verifying": set(),
}


# Every line the panel can add for this computer, long.
_WORDY_PICK: dict[str, object] = {
    "visible": True,
    "recommendedId": "a-model",
    "device": "Example Graphics Accelerator 9999 Ti OEM with a long name",
    "ramTotalBytes": 4.0 * 2**30,
    "belowMinimum": True,
}


def _state(bridge: ConsoleBridge, state: str) -> None:
    fields = {"bytesTotal": float(_BIG_BYTES), "sha256": _SHA, "allowed": True}
    _seed(bridge, state=state, **fields, **_STATE_FIELDS[state])


@pytest.mark.usefixtures("qapp", "models_root")
def test_panel_fits_and_offers_actions_in_every_state() -> None:
    """At 1000x520 every control is on screen or scrolls into it; each state offers its row.

    Mutation caught: the panel outside its ``Flickable`` (the controls below
    the fold become offenders).
    """
    bridge = make_bridge(_Factory())
    with _panel_view(bridge) as view:
        panel = _item(view, "firstRunPanel")
        results: dict[str, tuple[set[str], tuple[str, ...]]] = {}
        for state in _PANEL_ROWS:
            _state(bridge, state)
            report = fit_report(view, root=panel)
            _LOG.info(
                "%s: controls=%d containers=%d offenders=%s offered=%s",
                state,
                report.controls,
                report.containers,
                report.offenders,
                sorted(_offered(view)),
            )
            results[state] = (_offered(view), report.offenders)

    assert {state: offered for state, (offered, _) in results.items()} == _PANEL_ROWS
    assert {state: offenders for state, (_, offenders) in results.items()} == dict.fromkeys(
        _PANEL_ROWS, ()
    )


@pytest.mark.usefixtures("qapp", "models_root")
@pytest.mark.parametrize("state", _PANEL_ROWS)
def test_panel_and_its_edge_stay_in_the_window(state: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """At 1000x520 the whole panel is on show, and so is each control the keyboard reaches.

    With all a state can say: a long name of the graphics card, too little
    memory, a long error. Mutation caught: the panel as tall as what it holds;
    a control focused where nobody sees it.
    """
    bridge = make_bridge(_Factory())
    with _panel_view(bridge) as view:
        _state(bridge, state)
        if state == "failed":
            _seed(bridge, error="The download failed, and here is why. " * 6)
        panel = _item(view, "firstRunPanel")
        window = QRectF(0, 0, view.width(), view.height())
        plain = panel.mapRectToScene(QRectF(0, 0, panel.width(), panel.height()))
        monkeypatch.setattr(bridge, "_first_run_info", lambda: _WORDY_PICK)
        bridge._publish_first_run()
        _spin(50)
        full = panel.mapRectToScene(QRectF(0, 0, panel.width(), panel.height()))
        hidden: list[str] = []
        controls = [i for i in items_of(view, panel) if i.isVisible() and i.activeFocusOnTab()]
        for control in controls:
            control.forceActiveFocus(Qt.FocusReason.TabFocusReason)
            _spin(20)
            place = control.mapRectToScene(QRectF(0, 0, control.width(), control.height()))
            if not full.contains(place):
                hidden.append(control.objectName())

    _LOG.info("%s: %s, with every line %s; %d controls", state, plain, full, len(controls))
    assert window.contains(plain)
    assert window.contains(full)
    assert len(controls) >= len(_PANEL_ROWS[state])
    assert hidden == []


@pytest.mark.usefixtures("qapp", "models_root")
@pytest.mark.parametrize("state", ["missing", "downloading"])
def test_byte_counts_above_2_31_render(state: str) -> None:
    """A 2,497,281,120-byte model reads 2.5 GB; no count wraps to a negative number."""
    bridge = make_bridge(_Factory())
    with _panel_view(bridge) as view:
        _state(bridge, state)
        if state == "downloading":
            _seed(bridge, bytesDone=2.2e9)
        texts = shown_texts(view)

    _LOG.info("%s: %s", state, texts)
    assert any("2.5 GB" in text for text in texts)
    assert [text for text in texts if any(f"-{digit}" in text for digit in "0123456789")] == []


@pytest.mark.usefixtures("qapp", "models_root")
def test_backoff_line_shows_attempt_and_wait() -> None:
    """A retry wait shows its seconds and attempt; outside one, nothing reads null or NaN."""
    bridge = make_bridge(_Factory())
    with _panel_view(bridge) as view:
        _state(bridge, "downloading")
        _seed(bridge, attempt=3, retryInSeconds=4.0)
        line = _item(view, "acqRetrying")
        waiting = (line.isVisible(), cast("str", line.property("text")))
        _seed(bridge, attempt=1, retryInSeconds=None)
        idle = (line.isVisible(), shown_texts(view))

    _LOG.info("waiting: %s; idle: %s", waiting, idle)
    shown, text = waiting
    assert shown
    assert all(fact in text for fact in ("4", "3", str(acquisition.MAX_ATTEMPTS)))
    hidden, texts = idle
    assert not hidden
    blanks = ("null", "undefined", "NaN")
    assert [text for text in texts if any(word in text for word in blanks)] == []


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("kind", ["unreachable", "network"])
def test_backoff_line_names_only_a_true_total(
    kind: str, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry wait names a total of attempts only when that many will run.

    The transfer is the real one on a fake clock, against a port nothing
    listens on (an unreachable host) or a hub answering every request 503 (a
    network failure). Every wait the bridge published is shown in the panel,
    and a total it names is held to the attempts the transfer then made. The
    unfixed line told a host that gets 2 attempts it had 5.
    """
    entry = model_entry("T-S")
    models_root.use_catalog(entry)
    clock = [0.0]

    def advance(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr(acquisition, "_now", lambda: clock[0])
    monkeypatch.setattr(acquisition, "_sleep", advance)
    bridge = make_bridge(_Factory())
    published: list[dict[str, object]] = []
    _ = bridge.downloadChanged.connect(lambda: published.append(dict(_info(bridge))))
    with contextlib.ExitStack() as stack:
        if kind == "network":
            hub = stack.enter_context(FakeHub({f"{entry.repo_id}/{entry.filename}": model_bytes()}))
            hub.script = [503] * acquisition.MAX_ATTEMPTS
            monkeypatch.setenv("HF_ENDPOINT", hub.url)
        else:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = cast("tuple[str, int]", probe.getsockname())[1]
            monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{port}")
        bridge.beginDownload(entry.id)
        _settle(bridge, lambda: _info(bridge)["state"] == "failed")
    failure = _info(bridge)["errorKind"]
    made = max(cast("int", info["attempt"]) for info in published)
    waits = [info for info in published if info["retryInSeconds"] is not None]
    lines: list[str] = []
    with _panel_view(bridge) as view:
        for info in waits:
            _seed(bridge, **info)
            lines.append(cast("str", _item(view, "acqRetrying").property("text")))
    # The total each wait's line names, by the attempt it waits for.
    totals: dict[int, int | None] = {}
    for info, line in zip(waits, lines, strict=True):
        found = re.search(r"of (\d+)", line)
        totals[cast("int", info["attempt"])] = None if found is None else int(found[1])

    _LOG.info("%s: %d attempts; lines %s", kind, made, sorted(set(lines)))
    assert failure == kind
    assert waits
    assert all(line.startswith("Retrying") for line in lines)
    assert set(totals.values()) <= {None, made}
    if kind == "network":
        assert made == acquisition.MAX_ATTEMPTS
        assert {attempt for attempt, total in totals.items() if total} == set(range(3, made + 1))


@pytest.mark.usefixtures("qapp")
def test_failed_download_offers_retry(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused server fails the download; Retry, a model file and Not now stay offered.

    The transfer is the real one against a loopback port nothing listens on,
    so each try is refused at once and gets one retry; the retry wait runs on
    a fake clock. Retry starts a second round of attempts. The unfixed
    overlay disables its only button and a second click makes 0 attempts.
    """
    models_root.use_catalog(model_entry("T-S"))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = cast("tuple[str, int]", probe.getsockname())[1]
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{port}")
    clock = [0.0]

    def advance(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr(acquisition, "_now", lambda: clock[0])
    monkeypatch.setattr(acquisition, "_sleep", advance)
    connections = count_connections(monkeypatch)
    bridge = make_bridge(_Factory())
    attempts: list[int] = []
    with _main_window(bridge) as window:
        for name in ("acqDownload", "acqRetry"):
            before = len(connections)
            assert _click(window, _item(window, name)), name
            _settle(bridge, lambda: _info(bridge)["state"] == "failed")
            _spin()
            attempts.append(len(connections) - before)
        retry, use_file = _item(window, "acqRetry"), _item(window, "acqUseFile")
        offered = _offered(window)
        primary = (retry.property("primary"), use_file.property("primary"))
        enabled = retry.isEnabled()
        error = cast("str", _item(window, "firstRunError").property("text"))

    _LOG.info("attempts per click %s; offered %s", attempts, sorted(offered))
    assert _info(bridge)["errorKind"] == "unreachable"
    assert error == _info(bridge)["error"] == bridge_mod._error_text("unreachable")
    assert all(1 <= count <= 2 for count in attempts)
    assert enabled
    assert {"acqRetry", "acqUseFile", "acqNotNow"} <= offered
    assert primary == (False, True)


@pytest.mark.usefixtures("qapp")
def test_not_now_releases_the_app(models_root: ModelsRoot) -> None:
    """Not now hides the panel for the session and gives the shell back its input."""
    models_root.use_catalog(model_entry("T-S"))
    bridge = make_bridge(_Factory())
    with _main_window(bridge) as window:
        overlay = _item(window, "firstRunOverlay")
        before = (_first_run(bridge)["visible"], overlay.isVisible())
        assert _click(window, _item(window, "acqNotNow"))
        _spin()
        after = (_first_run(bridge)["visible"], overlay.isVisible())
        held = cast("bool", overlay.property("holdsFocus"))

    _LOG.info("visible before %s, after %s", before, after)
    assert before == (True, True)
    assert after == (False, False)
    assert held is False


# Failures where retrying cannot help put the model file first.
_FILE_FIRST: frozenset[str] = frozenset({"tls", "unreachable", "offline"})


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("kind", "reason"),
    [("tls", "unverified"), ("tls", "clock"), ("unreachable", ""), ("network", "")],
    ids=["tls", "tls-clock", "unreachable", "network"],
)
def test_tls_failure_shows_manual_route(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, kind: ErrorKind, reason: str
) -> None:
    """A failed panel names the file to fetch another way: address, exact size, SHA-256.

    After Not now the Summary screen's strip names the same file and puts the
    same action first. Fails if a failed panel names no file to import, or
    keeps Retry primary when retrying cannot help. A wrong clock says to correct it and Retry,
    and Retry is there.
    """
    entry = model_entry("T-S")
    models_root.use_catalog(entry)
    endpoint = "https://hub.example.test"
    monkeypatch.setenv("HF_ENDPOINT", endpoint)
    _ = _stub_download(monkeypatch, _fail(AcquisitionError(kind, reason)))
    bridge = make_bridge(_Factory())
    with _main_window(bridge) as window:
        assert _click(window, _item(window, "acqDownload"))
        _settle(bridge, lambda: _info(bridge)["state"] == "failed")
        _spin()
        fields = {
            name: cast("str", _item(window, name).property("text"))
            for name in ("acqUrl", "acqSize", "acqSha256")
        }
        retry, use_file = _item(window, "acqRetry"), _item(window, "acqUseFile")
        primary = (retry.property("primary"), use_file.property("primary"))
        retry_live = (retry.isVisible(), retry.isEnabled())
        texts = shown_texts(window)
        offered = _offered(window)
        bridge.dismissFirstRun()
        _spin()
        bar = _item(window, "modelStrip")
        strip_fields = {
            name: cast("str", _item(window, name, bar).property("text")) for name in fields
        }
        strip_primary = tuple(
            _item(window, name, bar).property("primary") for name in ("acqRetry", "acqUseFile")
        )

    _LOG.info("%s/%s: fields %s, primary (retry, file) %s", kind, reason, fields, primary)
    _LOG.info("strip: fields %s, primary %s", strip_fields, strip_primary)
    assert (strip_fields, strip_primary) == (fields, primary)
    assert set(fields) <= offered
    assert fields["acqUrl"] == _info(bridge)["url"]
    assert fields["acqUrl"] == (
        f"{endpoint}/{entry.repo_id}/resolve/{entry.revision}/{entry.filename}"
    )
    assert fields["acqSha256"] == entry.sha256
    assert str(entry.size_bytes) in fields["acqSize"]
    assert primary == ((False, True) if kind in _FILE_FIRST else (True, False))
    assert retry_live == (True, True)
    assert [text for text in texts if "inspect" in text.lower()] == []
    if reason == "clock":
        assert _info(bridge)["error"] == bridge_mod._error_text("tls", "clock")


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("wait_ms", [_HOLD_MS, _SHORT_HOLD_MS], ids=["pick-arrives", "wait-ends"])
def test_download_waits_for_recommendation(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, wait_ms: int
) -> None:
    """Download stays held until the machine's pick arrives, or the wait ends.

    The model check lists the folder while the machine is still being read,
    so the panel shows the default first. Held, a click starts nothing; once
    the pick arrives, Download fetches it. With a short wait and no pick yet,
    Download fetches the default the card shows. Fails if Download is live
    before the recommendation, or the slot downloads a subject other than the
    displayed id.
    """
    standard, light = _tiers()[:2]
    models_root.use_catalog(standard, light)
    pick = hardware.TierRecommendation("T-L", below_minimum=False, device=None)

    def recommend(*_args: object, **_kwargs: object) -> hardware.TierRecommendation:
        return pick

    monkeypatch.setattr(bridge_mod, "recommend_tier", recommend)
    calls = _stub_download(monkeypatch, _fail(AcquisitionError("network")))
    release = threading.Event()

    def probe() -> hardware.HardwareReport:
        _ = release.wait(_WAIT_S)
        return fake_report(16 * _GIB)

    bridge = ConsoleBridge(summarizer_factory=_Factory(), synchronous=False, hardware_probe=probe)
    held: tuple[bool, str, bool] = (True, "", True)
    # The held machine read keeps a pool thread; the model check needs a second,
    # which the pool's default size gives a one-core host no room for.
    threads = bridge._pool.maxThreadCount()
    bridge._pool.setMaxThreadCount(max(threads, 2))
    try:
        with _main_window(bridge) as window:
            overlay = _item(window, "firstRunOverlay")
            assert overlay.setProperty("recommendationWaitMs", wait_ms)
            bridge.start_up()
            bridge.checkModel()  # the listing beats the machine read
            _until(lambda: _first_run(bridge)["visible"] is True, "shown")
            download = _item(window, "acqDownload")
            if wait_ms == _HOLD_MS:
                text = cast("str", download.property("text"))
                held = (download.isEnabled(), text, _click(window, download))
                release.set()
                _settle(bridge, lambda: _info(bridge)["modelId"] == "T-L")
            else:
                _until(lambda: overlay.property("waited") is True, "done waiting")
            shown = (_info(bridge)["modelId"], _item(window, "firstRunModel").property("text"))
            assert _click(window, download)
            _until(lambda: _info(bridge)["state"] == "failed", "failed")
    finally:
        release.set()
        # The machine read ends and its model check runs before the bridge goes.
        _settle(bridge, lambda: bridge._report is not None)
        assert bridge._pool.waitForDone(int(_WAIT_S * 1000))
        bridge._pool.setMaxThreadCount(threads)
        QCoreApplication.processEvents()

    _LOG.info("held %s; shown %s; calls %s", held, shown, calls)
    if wait_ms == _HOLD_MS:
        enabled, text, clicked = held
        assert (enabled, clicked) == (False, False)
        assert "check" in text.lower()
        assert shown == ("T-L", light.name)
    else:
        assert shown == ("T-S", standard.name)
    assert calls == [shown[0]]


def _tab_walk(window: QQuickWindow) -> list[str]:
    """The object names of the items Tab visits until it comes round."""
    seen: list[QQuickItem] = []
    for _ in range(_MAX_TABS):
        QTest.keyClick(window, Qt.Key.Key_Tab)
        focused = cast("QQuickItem | None", window.activeFocusItem())
        if focused is None or focused in seen:
            break
        seen.append(focused)
    return [item.objectName() for item in seen]


def _block(source: list[str], name: str) -> str:
    """The QML object block whose ``objectName`` is ``name``."""
    (line,) = [i for i, text in enumerate(source) if f'objectName: "{name}"' in text]
    start = max(i for i in range(line) if source[i].rstrip().endswith("{"))
    depth, end = 0, start
    for end in range(start, len(source)):
        depth += source[end].count("{") - source[end].count("}")
        if depth == 0:
            break
    return "\n".join(source[start : end + 1])


@pytest.mark.usefixtures("qapp", "models_root")
def test_first_run_controls_take_tab_focus() -> None:
    """Tab reaches every action and field of the panel, the strip and Config's model section.

    On a failure that includes every field of the file's facts. Neither the
    actions file nor the strip holds a bare mouse area, and each field has a
    name a screen reader reads.
    """
    bridge = make_bridge(_Factory())
    walks: dict[str, tuple[set[str], list[str]]] = {}
    for qml in ("FirstRunOverlay.qml", "SummaryScreen.qml"):
        if qml == "SummaryScreen.qml":
            bridge.dismissFirstRun()  # the strip shows once the panel is gone
        with screen_view(bridge, qml) as view:
            for state in ("missing", "partial", "failed"):
                _state(bridge, state)
                if state == "failed":
                    _seed(bridge, errorKind="tls")
                walks[f"{qml} {state}"] = (_offered(view), _tab_walk(view))
    with screen_view(bridge, "ConfigScreen.qml") as view:
        _seed(bridge, state="verified")
        walks["ConfigScreen.qml"] = ({"configModelAction", "configImport"}, _tab_walk(view))
    sources = {
        name: (_QML_DIR / "App" / name).read_text(encoding="utf-8")
        for name in ("AcquisitionActions.qml", "ModelStrip.qml")
    }
    fields = ("acqUrl", "acqSize", "acqSha256")
    actions = sources["AcquisitionActions.qml"].splitlines()
    named = [name for name in fields if "Accessible.name:" in _block(actions, name)]

    for where, (offered, order) in walks.items():
        _LOG.info("%s: offered %s, Tab order %s", where, sorted(offered), order)
    mouse_areas = {name: source.count("MouseArea") for name, source in sources.items()}
    _LOG.info("mouse areas %s, named fields %s", mouse_areas, named)
    assert all(sources.values())
    assert mouse_areas == dict.fromkeys(sources, 0)
    assert named == list(fields)
    assert {"acqUrl", "acqUseFile"} <= walks["SummaryScreen.qml failed"][0]
    for offered, order in walks.values():
        assert order
        assert offered <= set(order)


# -- Config's model section and the Summary screen's model strip ------------ #

# Config's model control per file status: its text, None where it is absent.
_CONFIG_CONTROL: dict[str, str | None] = {
    "missing": None,
    "partial": "Resume",
    "verified": "Verify",
    "damaged": "Repair",
    "local": None,
}
# A word each status line must carry.
_CONFIG_STATUS: dict[str, str] = {
    "missing": "NOT DOWNLOADED",
    "partial": "PARTIAL",
    "verified": "VERIFIED",
    "damaged": "DAMAGED",
    "local": "IMPORTED",
}


def _config_model(view: QQuickView) -> tuple[str, str | None, list[str]]:
    """Config's model status line, its control's text (None when absent) and every text shown."""
    status = cast("str", _item(view, "configModelStatus").property("text"))
    action = _item(view, "configModelAction")
    shown = cast("str", action.property("text")) if action.isVisible() else None
    return status, shown, shown_texts(view, _item(view, "configModel"))


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("case", list(_CONFIG_CONTROL))
def test_config_model_control_per_state(
    case: str, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Config shows the model file's last result and the one control that result allows.

    Verified offers Verify, damaged Repair with the bytes and the host it
    downloads from, partial Resume, a local or a missing file nothing; a
    model file can always be chosen. Only a verified file reads VERIFIED,
    with the day it was hashed. Repair and Resume download the map's model.
    """
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    setup, _ = _STATUS_CASES[case]
    setup(models_root, entry)
    calls = _stub_download(monkeypatch, _fail(AcquisitionError("network")))
    bridge = make_bridge(_Factory())
    info = _info(bridge)
    with screen_view(bridge, "ConfigScreen.qml") as view:
        status, shown, texts = _config_model(view)
        note = cast("str", _item(view, "configModelNote").property("text"))
        importable = _item(view, "configImport").isVisible()
        if shown in {"Repair", "Resume"}:
            assert _click(view, _item(view, "configModelAction"))
            _settle(bridge, lambda: _info(bridge)["state"] == "failed")

    _LOG.info("%s: status %r, control %r, note %r; texts %s", case, status, shown, note, texts)
    assert shown == _CONFIG_CONTROL[case]
    assert _CONFIG_STATUS[case] in status
    # The model's own line, and its row in the list below.
    assert sorted(text for text in texts if "VERIFIED" in text) == (
        ["VERIFIED", status] if case == "verified" else []
    )
    assert "every load" not in status
    assert importable
    if case == "verified":
        assert cast("str", info["hashedAt"])[:10] in status
    if case == "damaged":
        assert cast("str", info["host"]) in note
        assert "GB" in note
    assert calls == ([info["modelId"]] if shown in {"Repair", "Resume"} else [])


@pytest.mark.usefixtures("qapp")
def test_verified_label_only_for_verified_state(models_root: ModelsRoot) -> None:
    """AC-P1-5-24: of all download states only ``verified`` says VERIFIED, with the day of the hash.

    The folder is empty, so no row of the list below may say it either. Every
    state carries a hash date. Mutation caught: any other state sharing the
    verified line, as every file present did in v2.0.1.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    bridge = make_bridge(_Factory())
    lines: dict[str, str] = {}
    labelled: dict[str, list[str]] = {}
    with screen_view(bridge, "ConfigScreen.qml") as view:
        for state in acquisition.DOWNLOAD_STATES:
            info = acquisition.idle_download_info(
                state=state, model_id=entry.id, name=entry.name, bytes_total=2e9
            )
            info["hashedAt"] = "2026-01-02T03:04:05Z"
            bridge._set_download_info(info)
            assert _info(bridge)["state"] == state
            lines[state], _, _ = _config_model(view)
            found = [text for text in shown_texts(view) if "VERIFIED" in text]
            if found:
                labelled[state] = found

    _LOG.info("states driven: %d; lines %s; VERIFIED in %s", len(lines), lines, labelled)
    assert len(lines) == len(acquisition.DOWNLOAD_STATES) > 0
    # No model is in use, so the line names the one it is about.
    assert labelled == {"verified": [f"● VERIFIED {entry.name} · hashed 2026-01-02"]}
    # No two lines alike: the screen followed every state.
    assert len(set(lines.values())) == len(lines)


@pytest.mark.usefixtures("qapp")
def test_config_after_verify_without_verdict(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Verify that could not read the file says why in Config and offers Verify again.

    The model stays loaded and the strip stays away; the second Verify,
    with the file readable, ends verified.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    _ = models_root.write_verified(entry)
    bridge = make_bridge(_Factory())

    def unreadable(*_args: object, **_kwargs: object) -> str:
        raise OSError(errno.EIO, "read failed")

    real_hash = acquisition._hash_file
    monkeypatch.setattr(acquisition, "_hash_file", unreadable)
    bridge.verifyModel()
    failure = _info(bridge)
    with screen_view(bridge, "ConfigScreen.qml") as view:
        status, shown, _texts = _config_model(view)
        monkeypatch.setattr(acquisition, "_hash_file", real_hash)
        assert _click(view, _item(view, "configModelAction"))
        _settle(bridge, lambda: _info(bridge)["state"] == "verified")
        after, _, _ = _config_model(view)

    _LOG.info("no verdict: %r, status %r, control %r; after %r", failure, status, shown, after)
    assert (failure["state"], failure["errorKind"]) == ("failed", "source")
    assert bridge.property("modelState") == "ready"
    assert status == failure["error"]
    assert shown == "Verify"
    assert "VERIFIED" in after


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("retired", [True, False], ids=["retired", "catalog"])
def test_damaged_file_offers_repair_only_where_one_can_happen(
    *, retired: bool, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A damaged retired file offers Verify and no Repair; a damaged catalog file Repair.

    No download may fetch a retired model again, so a Repair there, even a
    greyed one, promises what can never happen. Its Verify hashes the file
    and downloads nothing. Mutation caught: Config offering Repair for every
    damaged file.
    """
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")
    entry = model_entry("old-model", retired=retired, seed=1)
    models_root.use_catalog(entry, model_entry("new-model", seed=2))
    _ = models_root.write_damaged(entry, smaller=False)  # full size: Verify must hash it
    calls = _stub_download(monkeypatch, _fail(AcquisitionError("network")))
    hashed: list[Path] = []
    real_hash = acquisition._hash_file

    def counted(
        path: Path, *, total: int, on_progress: Callable[[TransferProgress], None] | None
    ) -> str:
        hashed.append(path)
        return real_hash(path, total=total, on_progress=on_progress)

    monkeypatch.setattr(acquisition, "_hash_file", counted)
    bridge = make_bridge(_Factory())
    before = _info(bridge)
    with screen_view(bridge, "ConfigScreen.qml") as view:
        _status, shown, texts = _config_model(view)
        note = cast("str", _item(view, "configModelNote").property("text"))
        if shown == "Verify":
            assert _click(view, _item(view, "configModelAction"))
            _settle(bridge, lambda: bridge._acq is None and bool(hashed))

    _LOG.info("retired %s: control %r, note %r, hashed %d", retired, shown, note, len(hashed))
    assert (before["modelId"], before["state"]) == (entry.id, "damaged")
    assert bridge.property("modelDownloadable") == (not retired)
    if retired:
        assert shown == "Verify"
        assert not [text for text in texts if "Repair" in text]
        assert note == ""
        assert hashed == [models_root.file(entry)]
        assert _info(bridge)["state"] == "damaged"
    else:
        assert shown == "Repair"
        assert not hashed
    assert calls == []


@pytest.mark.usefixtures("qapp")
def test_strip_matches_panel_after_not_now(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """After Not now the Summary screen's strip offers the panel's actions, less its dismissals.

    It fits the smallest window with the longest failure shown, and a
    document opens while the download runs.
    """
    entry = model_entry("T-S", seed=1)  # the bytes the gated transfer writes
    models_root.use_catalog(entry)
    bridge = make_bridge(_Factory(), synchronous=False)  # the download must run beside the test
    _settle(bridge, lambda: _first_run(bridge)["visible"] is True)
    at_rest = _info(bridge)
    panel: dict[str, set[str]] = {}
    strip: dict[str, set[str]] = {}
    release, started = threading.Event(), threading.Event()
    _gated_download(monkeypatch, release, started)
    document = tmp_path / "notes.txt"
    _ = document.write_text("A short note.", encoding="utf-8")
    with _main_window(bridge) as window:
        window.resize(_WIDTH, _HEIGHT)
        overlay, bar = _item(window, "firstRunOverlay"), _item(window, "modelStrip")
        for state in _PANEL_ROWS:
            _state(bridge, state)
            panel[state] = _offered(window, overlay)
        hidden_under_panel = bar.isVisible()
        bridge.dismissFirstRun()
        for state in _PANEL_ROWS:
            _state(bridge, state)
            strip[state] = _offered(window, bar)
        _state(bridge, "failed")
        _seed(bridge, errorKind="tls")  # the longest strip: the file's facts on show
        report = fit_report(window, _item(window, "summaryScreen"))
        _seed(bridge, **at_rest)
        assert _click(window, _item(window, "acqDownload", bar))
        try:
            assert started.wait(_WAIT_S)
            bridge.loadDocument(document.as_uri())
            _until(lambda: bridge.property("hasDoc") is True, "a document while downloading")
            downloading = (_info(bridge)["state"], bar.isVisible())
        finally:
            release.set()
        _settle(bridge, lambda: _loaded_key(bridge) is not None)
        _spin()
        ready = bar.isVisible()

    _LOG.info("panel %s; strip %s; fit %s; downloading %s", panel, strip, report, downloading)
    assert hidden_under_panel is False
    dismissals = {"acqNotNow", "acqContinue"}
    assert strip == {state: offered - dismissals for state, offered in panel.items()}
    assert report.controls >= len(strip["failed"])
    assert report.offenders == ()
    assert downloading == ("downloading", True)
    assert ready is False
