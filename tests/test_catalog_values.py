# SPDX-License-Identifier: MIT
"""The catalog's values hold the recommended-set rules, and the incumbent stays pinned.

The first two tests fail on a tree where only a four-field default model exists (no
catalog, no hash, no revision): that model could not tell its own file from a
damaged or substituted one.
"""

from __future__ import annotations

import logging

from docsummarizer.hardware import KIND_DISCRETE, GpuDevice, HardwareReport, recommend_tier
from docsummarizer.model_manager import CATALOG, DEFAULT_MODEL_ID

_LOG = logging.getLogger(__name__)

_LICENSES = {"Apache-2.0", "MIT"}
# Machine-total RAM class -> the peak process memory an entry of that class may need.
_ENVELOPE_MB = {7.0: 4096, 14.0: 8192}
_MAX_RECOMMENDED = 3
_MAX_DEFAULT_BYTES = 3_200_000_000

_INCUMBENT_ID = "qwen3-4b-instruct-2507-q4_k_m"


def test_catalog_values() -> None:
    """Every recommended entry fits its class; the default is first, retired entries last."""
    recommended = [entry for entry in CATALOG if not entry.retired]
    _LOG.info("catalog entries: %s, non-retired: %s", len(CATALOG), len(recommended))
    assert CATALOG
    assert recommended

    for entry in recommended:
        assert entry.license in _LICENSES
        assert entry.min_ram_gb in _ENVELOPE_MB
        assert entry.peak_rss_mb <= _ENVELOPE_MB[entry.min_ram_gb]
    assert sum(entry.min_vram_gb is not None for entry in recommended) <= 1

    assert len(recommended) <= _MAX_RECOMMENDED
    tiers = [entry.min_ram_gb for entry in recommended]
    assert len(set(tiers)) == len(tiers)

    default = next(entry for entry in recommended if entry.id == DEFAULT_MODEL_ID)
    assert default.min_vram_gb is None
    assert default.size_bytes <= _MAX_DEFAULT_BYTES

    filenames = [entry.filename for entry in CATALOG]
    assert len(set(filenames)) == len(filenames)
    assert CATALOG[0] is default
    retired_flags = [entry.retired for entry in CATALOG]
    assert retired_flags == sorted(retired_flags)


def test_incumbent_entry_pinned() -> None:
    """The incumbent's identity never changes; it is the default or retired, never dropped."""
    incumbent = next(entry for entry in CATALOG if entry.id == _INCUMBENT_ID)
    assert incumbent.repo_id == "unsloth/Qwen3-4B-Instruct-2507-GGUF"
    assert incumbent.filename == "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
    assert incumbent.revision == "a06e946bb6b655725eafa393f4a9745d460374c9"
    assert incumbent.sha256 == "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
    assert incumbent.size_bytes == 2497281120
    assert incumbent.license == "Apache-2.0"
    assert incumbent.id == DEFAULT_MODEL_ID or incumbent.retired


_GIB = 2**30
_MIB = 2**20


def _machine(
    ram_total: int, *, gpus: tuple[GpuDevice, ...] = (), lib_set: str = "cpu"
) -> HardwareReport:
    return HardwareReport(
        cpu_logical=8,
        cpu_physical=4,
        cpu_performance=4,
        ram_total=ram_total,
        ram_available=ram_total // 2,
        lib_set=lib_set,
        lib_reason="test",
        gpus=gpus,
    )


def _card(vram_gib: float) -> GpuDevice:
    vram = int(vram_gib * _GIB)
    return GpuDevice(
        index=0,
        name="Vulkan0",
        description="Example Graphics",
        kind=KIND_DISCRETE,
        vram_total=vram,
        vram_free=vram,
        device_id=None,
    )


def test_recommend_tier_on_catalog() -> None:
    """The shipped catalog's picks on common machines: 16 GiB minus what the system keeps.

    16 GiB less 635 MiB or 2 GiB gets the default; about 8 GiB gets the light
    tier when one exists, else the smallest says the machine is below it;
    6.5 GiB gets the smallest, below. A graphics-card tier is never picked
    without a card, and is picked on a card with exactly its memory.
    Proved by setting ``min_ram_gb`` to 16.0 — the 16 GiB - 635 MiB case then fails.
    """
    live = [entry for entry in CATALOG if not entry.retired]
    default = next(entry for entry in live if entry.id == DEFAULT_MODEL_ID)
    processor = [entry for entry in live if entry.min_vram_gb is None]
    smallest = min(processor, key=lambda entry: entry.min_ram_gb)
    light = max(
        (entry for entry in processor if entry.min_ram_gb < default.min_ram_gb),
        key=lambda entry: entry.min_ram_gb,
        default=None,
    )
    graphics = next((entry for entry in live if entry.min_vram_gb is not None), None)

    def pick(report: HardwareReport) -> tuple[str, bool]:
        tier = recommend_tier(report, CATALOG, "auto", guard_suspended=False)
        _LOG.info("%.2f GiB, %d card(s): %s", report.ram_total / _GIB, len(report.gpus), tier)
        return tier.entry_id, tier.below_minimum

    without_card = {
        "16 GiB - 635 MiB": pick(_machine(16 * _GIB - 635 * _MIB)),
        "16 GiB - 2 GiB": pick(_machine(14 * _GIB)),
        "8 GiB - 635 MiB": pick(_machine(8 * _GIB - 635 * _MIB)),
        "6.5 GiB": pick(_machine(int(6.5 * _GIB))),
    }
    assert without_card == {
        "16 GiB - 635 MiB": (DEFAULT_MODEL_ID, False),
        "16 GiB - 2 GiB": (DEFAULT_MODEL_ID, False),
        "8 GiB - 635 MiB": (smallest.id, True) if light is None else (light.id, False),
        "6.5 GiB": (smallest.id, True),
    }

    card_gib = 8.0 if graphics is None else graphics.min_vram_gb or 0.0
    with_card = pick(_machine(16 * _GIB, gpus=(_card(card_gib),), lib_set="vulkan"))
    assert with_card == ((DEFAULT_MODEL_ID if graphics is None else graphics.id), False)
