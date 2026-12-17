# SPDX-License-Identifier: MIT
"""The first-run map: when the panel shows, and the model it recommends for this machine.

The bridge reads the machine once at start-up, picks the catalog model it
fits, and only then checks the model, so the first download map already
names the pick.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtGui import QGuiApplication

from docsummarizer import hardware
from docsummarizer.settings import load_settings, save_settings
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.bridge import ConsoleBridge
from tests.acquisition_fakes import count_connections
from tests.acquisition_support import (
    ModelsRoot,
    fake_report,
    make_bridge,
    model_bytes,
    model_entry,
)
from tests.test_bridge_acquisition import _info, _loaded_key, _settle
from tests.test_load_entry import _Factory

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from docsummarizer.acquisition import TransferProgress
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
