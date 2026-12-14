# SPDX-License-Identifier: MIT
"""The catalog's values hold the recommended-set rules, and the incumbent stays pinned.

Both tests fail on a tree where only a four-field default model exists (no
catalog, no hash, no revision): that model could not tell its own file from a
damaged or substituted one.
"""

from __future__ import annotations

import logging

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
