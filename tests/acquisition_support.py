# SPDX-License-Identifier: MIT
"""Model-folder fixtures for the bridge's acquisition tests.

Catalog entries here are synthetic: each is pinned to small model bytes the
tests write, so a file can be verified, unchecked, damaged or partial in
milliseconds. ``models_root`` points the bridge's catalog at them.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import logging
import tempfile
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from docsummarizer import acquisition, hardware
from docsummarizer.model_files import resolve_models_dir
from docsummarizer.model_manager import DEFAULT_MODEL, DEFAULT_MODEL_ID
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.bridge import ConsoleBridge, SummarizerFactory
from tests.acquisition_fakes import entry_for, payload
from tests.gguf_writer import write_model_gguf

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from docsummarizer.model_manager import ModelConfig

_LOG = logging.getLogger(__name__)

# The bytes each pinned hash stands for, so a writer needs only the entry.
_PINNED: dict[str, bytes] = {}


@functools.cache
def model_bytes(seed: int = 0) -> bytes:
    """A valid model file whose template renders: a header, then ``seed``'s 64 bytes."""
    with tempfile.TemporaryDirectory() as folder:
        header = write_model_gguf(Path(folder) / "m.gguf", chat_template="shape:ok").read_bytes()
    data = header + payload(64, seed)
    _PINNED[hashlib.sha256(data).hexdigest()] = data
    return data


def model_entry(model_id: str, *, retired: bool = False, seed: int = 0) -> ModelConfig:
    """A catalog entry named ``model_id``, pinned to ``model_bytes(seed)``."""
    return entry_for(
        model_bytes(seed),
        id=model_id,
        repo_id=f"owner/{model_id}",
        filename=f"{model_id}.gguf",
        retired=retired,
    )


def default_twin() -> ModelConfig:
    """The default model's entry, pinned to ``model_bytes()``: its id and file name."""
    return entry_for(
        model_bytes(),
        id=DEFAULT_MODEL_ID,
        repo_id=DEFAULT_MODEL.repo_id,
        filename=DEFAULT_MODEL.filename,
    )


@dataclasses.dataclass(frozen=True)
class ModelsRoot:
    """The bridge's models folder and the catalog it lists against."""

    path: Path
    monkeypatch: pytest.MonkeyPatch

    def use_catalog(self, *entries: ModelConfig) -> None:
        """Make ``entries`` the bridge's catalog; the first live one is the default."""
        self.monkeypatch.setattr(bridge_mod, "CATALOG", entries)
        default = next(entry for entry in entries if not entry.retired)
        self.monkeypatch.setattr(bridge_mod, "DEFAULT_MODEL_ID", default.id)

    def file(self, entry: ModelConfig) -> Path:
        """Where ``entry``'s file goes in this folder."""
        return self.path / entry.filename

    def write_unchecked(self, entry: ModelConfig) -> Path:
        """The pinned bytes with no verification record."""
        path = self.file(entry)
        _ = path.write_bytes(_PINNED[entry.sha256])
        return path

    def write_verified(self, entry: ModelConfig) -> Path:
        """The pinned bytes, hashed: their verification record says verified."""
        path = self.write_unchecked(entry)
        assert acquisition.verify(entry, path, self.path) == "verified"
        return path

    def write_damaged(self, entry: ModelConfig, *, smaller: bool = True) -> Path:
        """17 bytes, or the pinned size with other bytes and a record that says so."""
        path = self.file(entry)
        data = _PINNED[entry.sha256]
        if smaller:
            _ = path.write_bytes(data[:17])
        else:
            _ = path.write_bytes(bytes(byte ^ 0xFF for byte in data))
            assert acquisition.verify(entry, path, self.path) == "damaged"
        return path

    def write_partial(self, entry: ModelConfig, size: int) -> Path:
        """The first ``size`` pinned bytes as the download's resumable part."""
        part = acquisition.partial_path(entry, self.path)
        part.parent.mkdir(parents=True, exist_ok=True)
        _ = part.write_bytes(_PINNED[entry.sha256][:size])
        return part

    def install_verified(self) -> Path:
        """The default model's file, verified: the twin of ``gguf_writer.install_model()``."""
        return self.write_verified(default_twin())


def install_verified() -> Path:
    """``ModelsRoot.install_verified`` without the fixture, for a record built by hand.

    A load through the bridge's gate passes it as ``default_twin()``'s file;
    a test that also lists the folder needs ``models_root`` for the catalog.
    """
    entry = default_twin()
    models = resolve_models_dir(None)
    path = models / entry.filename
    _ = path.write_bytes(_PINNED[entry.sha256])
    assert acquisition.verify(entry, path, models) == "verified"
    return path


@pytest.fixture
def models_root(monkeypatch: pytest.MonkeyPatch) -> ModelsRoot:
    """The app-data models folder, with the bridge's catalog = the default's twin."""
    root = ModelsRoot(resolve_models_dir(None), monkeypatch)
    root.use_catalog(default_twin())
    return root


def fake_report(
    ram_total: int, *, gpus: tuple[hardware.GpuDevice, ...] = (), lib_set: str = "cpu"
) -> hardware.HardwareReport:
    """A machine with ``ram_total`` bytes, half of them free, and ``gpus``."""
    return hardware.HardwareReport(
        cpu_logical=8,
        cpu_physical=4,
        cpu_performance=4,
        ram_total=ram_total,
        ram_available=ram_total // 2,
        lib_set=lib_set,
        lib_reason="test",
        gpus=gpus,
    )


def make_bridge(
    factory: SummarizerFactory,
    *,
    synchronous: bool = True,
    report: hardware.HardwareReport | None = None,
) -> ConsoleBridge:
    """A bridge started as the app starts it: the machine read, then the model checked."""
    machine = report or fake_report(16 * 2**30)
    bridge = ConsoleBridge(
        summarizer_factory=factory, synchronous=synchronous, hardware_probe=lambda: machine
    )
    bridge.start_up()
    return bridge


@pytest.fixture
def download_state_spy(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Record the download state every bridge publishes; each must be one of the nine.

    Yields the states in the order published, across every bridge the test builds.
    """
    seen: list[str] = []
    original: Callable[..., None] = ConsoleBridge.__init__

    def init(bridge: ConsoleBridge, *args: object, **kwargs: object) -> None:
        original(bridge, *args, **kwargs)
        # Weak: a connection that held the bridge would keep it alive for ever.
        ref = weakref.ref(bridge)

        def record() -> None:
            alive = ref()
            if alive is not None:
                info = cast("dict[str, object]", alive.property("downloadInfo"))
                seen.append(cast("str", info["state"]))

        _ = bridge.downloadChanged.connect(record)

    monkeypatch.setattr(ConsoleBridge, "__init__", init)
    yield seen
    _LOG.info("download states published: %s", sorted(set(seen)))
    assert set(seen) <= set(acquisition.DOWNLOAD_STATES), seen
