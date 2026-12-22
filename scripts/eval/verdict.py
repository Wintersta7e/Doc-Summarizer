# SPDX-License-Identifier: MIT
"""Which model ships as the default, and which are recommended beside it.

Pure: no model and no I/O. The rules read finished measurements of several
models and apply the same fixed steps to each, so a decision can be repeated
when the runtime, the prompts or a model file changes.

A model is the incumbent (today's default) or a candidate for one tier: the
default (``t-s``), a small machine without a graphics card (``t-l``) or a
graphics card (``t-g``).

Gates, per model:
    E1 the base model and the file are under the same accepted licence.
    E2 the file is the published one, and every run loaded it.
    E3 its own chat template leaves reasoning off, and the app's render check passes.
    E4 no call came back empty or carried a reasoning marker.
    E5 no output opened or closed with conversation.
    E6 JSON calls complete no less often than the incumbent's.
    E7 output is in the right language no less often than the incumbent's.
    E8 it runs on every library set that ships.
    E9 its peak memory fits its tier.

Rules, for a model that would replace the incumbent:
    R1 every gate passes.
    R2 nothing the comparison gates got worse, in any cell or over the corpus.
    R3 (a) a primary metric improved over the whole corpus; or (b) all of them
       tied and the model is clearly faster without using more memory.
    R4 its file size, its time and its memory stay under fixed ceilings.

``T-L`` and ``T-G`` are those tiers' own conditions. A check that had nothing to
read fails: an absent measurement never counts as a pass.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from eval import metrics

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

LICENCES: tuple[str, ...] = ("Apache-2.0", "MIT")

# Half the memory installed on the tier's machine class: 8 GiB and 16 GiB.
TL_ENVELOPE_MIB: int = 4096
TS_ENVELOPE_MIB: int = 8192
# 0.875 of the installed size: a system reports less memory than it holds.
TIER_MIN_RAM_GB: Mapping[str, float] = {"t-l": 7.0, "t-s": 14.0, "t-g": 14.0}
VRAM_MARGIN_MIB: int = 1024

SIZE_CEILING_BYTES: int = 3_200_000_000
SPEED_STEP: float = 0.67  # of the incumbent's time: a difference a user notices
SLOWDOWN_CEILING: float = 1.25  # of the incumbent's time

PRIMARY_METRICS: tuple[str, ...] = ("M9", "M8", "M7", "M2")
_FAITHFULNESS = "M9"
# Every metric the comparison gates except reproducibility (the M12 family).
# Faithfulness also has one row per judge, matched by prefix in `_read_by_r2`.
R2_METRICS: tuple[str, ...] = (
    *(
        name
        for name in (*metrics.HARD_METRICS, *metrics.PROPORTION_METRICS)
        if not name.startswith("M12")
    ),
    _FAITHFULNESS,
)
MAX_RECOMMENDED: int = 3  # entries offered to a user: one per tier

AGGREGATE = "aggregate"

Role = Literal["incumbent", "t-s", "t-l", "t-g"]
Outcome = Literal["regression", "improvement", "tie", "insufficient", "advisory"]

_CATALOG_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
# What ranks two passing candidates, in the order of `_rank_key`.
_RANK_STEPS = (
    "primary improvements",
    "faithfulness share",
    "CPU time",
    "peak memory",
    "file size",
)
_RankKey = tuple[int, Fraction, float, int, int]


@dataclass(frozen=True)
class MetricCompare:
    """One metric of a model against a baseline model, in one cell or over the corpus."""

    metric: str
    cell: str  # `AGGREGATE`, or the comparison's cell key
    outcome: Outcome
    base: tuple[int, int]  # (numerator, denominator)
    cand: tuple[int, int]


@dataclass(frozen=True, kw_only=True)
class ModelEvidence:
    """Everything the rules read about one model."""

    label: str
    role: Role
    name: str
    repo_id: str
    filename: str
    revision: str
    sha256: str
    size_bytes: int
    lfs_oid: str  # the published file's sha256
    licence_base: str
    licence_gguf: str
    e3_template_ok: bool
    e3_render_ok: bool
    run_pins_match: bool
    m1: tuple[int, int, int]  # (calls, empty, with a reasoning marker)
    m3a: tuple[int, int]  # (outputs scored, hits)
    e8: Mapping[str, bool]  # library-set leg -> passed
    peak_rss_mib: int
    vram_full_mib: int | None  # with every layer on the graphics card
    cpu4_seconds: float  # the reference cases on four CPU threads
    n_ctx: int
    compare: Mapping[str, tuple[MetricCompare, ...]]  # baseline model's label -> rows


@dataclass(frozen=True)
class GateResult:
    """One check of one model, with the figures it read."""

    gate: str
    passed: bool
    detail: str


@dataclass(frozen=True, kw_only=True)
class CatalogRow:
    """The values the decision implies for one entry of the app's model catalog."""

    id: str
    name: str
    repo_id: str
    filename: str
    revision: str
    sha256: str
    size_bytes: int
    license: str
    n_ctx: int
    min_ram_gb: float
    min_vram_gb: float | None
    peak_rss_mb: int
    retired: bool


@dataclass(frozen=True)
class Verdict:
    """The decision: models by label, every check behind it, and the catalog it implies.

    ``tl`` is the default itself when it fits small machines; only a separate
    small model sets ``tl_needs_approval``.
    """

    default: str
    tl: str | None
    tg: str | None
    retired: tuple[str, ...]
    tl_needs_approval: bool
    checks: Mapping[str, tuple[GateResult, ...]]
    catalog: tuple[CatalogRow, ...]
    decision: str


def min_vram_gb(vram_full_mib: int) -> float:
    """The graphics memory a card needs: the measured use plus a margin, up to 0.1 GiB."""
    return -(-(vram_full_mib + VRAM_MARGIN_MIB) * 10 // 1024) / 10


def catalog_id(filename: str) -> str:
    """The catalog id of a model file: its lower-cased name without the suffix.

    Raises:
        ValueError: The name gives no valid id, a path for one.
    """
    slug = filename.lower().removesuffix(".gguf")
    if _CATALOG_ID.fullmatch(slug) is None:
        msg = f"no catalog id in file name {filename!r}"
        raise ValueError(msg)
    return slug


def _against(c: ModelEvidence, base: ModelEvidence) -> tuple[MetricCompare, ...]:
    rows = c.compare.get(base.label)
    if rows is None:
        msg = f"{c.label} has no comparison with {base.label}"
        raise ValueError(msg)
    return rows


def _no_regression(gate: str, rows: Sequence[MetricCompare]) -> GateResult:
    """Pass when ``rows`` measured something and none of it got worse."""
    measured = sum(1 for row in rows if row.cand[1] > 0)
    worse = [
        f"{row.metric} {row.cell} {row.base[0]}/{row.base[1]} -> {row.cand[0]}/{row.cand[1]}"
        for row in rows
        if row.outcome == "regression"
    ]
    detail = f"{measured} rows measured, worse: {', '.join(worse) or 'none'}"
    return GateResult(gate, measured > 0 and not worse, detail)


def _file_gates(c: ModelEvidence) -> tuple[GateResult, ...]:
    licence_ok = c.licence_base == c.licence_gguf and c.licence_base in LICENCES
    published = c.sha256 == c.lfs_oid
    return (
        GateResult("E1", licence_ok, f"base {c.licence_base}, file {c.licence_gguf}"),
        GateResult(
            "E2",
            published and c.run_pins_match,
            f"published file: {published}, every run loaded it: {c.run_pins_match}",
        ),
        GateResult(
            "E3",
            c.e3_template_ok and c.e3_render_ok,
            f"template default: {c.e3_template_ok}, render check: {c.e3_render_ok}",
        ),
    )


def _output_gates(c: ModelEvidence, base: ModelEvidence) -> tuple[GateResult, ...]:
    calls, empty, markers = c.m1
    scored, hits = c.m3a
    clean = (
        GateResult(
            "E4",
            calls > 0 and empty == 0 and markers == 0,
            f"{calls} calls, {empty} empty, {markers} with markers",
        ),
        GateResult("E5", scored > 0 and hits == 0, f"{scored} outputs scored, {hits} hits"),
    )
    if c.label == base.label:
        return (
            *clean,
            *(GateResult(gate, passed=True, detail="is the baseline") for gate in ("E6", "E7")),
        )
    rows = _against(c, base)
    return (
        *clean,
        _no_regression("E6", [row for row in rows if row.metric == "M5"]),
        _no_regression("E7", [row for row in rows if row.metric == "M2"]),
    )


def gates(
    c: ModelEvidence, base: ModelEvidence, *, envelope_mib: int, required_legs: Collection[str]
) -> tuple[GateResult, ...]:
    """E1 to E9 for ``c``, compared with the incumbent ``base``, inside one memory envelope."""
    legs = {leg: c.e8.get(leg) for leg in required_legs}
    states = {True: "passed", False: "failed", None: "not run"}
    return (
        *_file_gates(c),
        *_output_gates(c, base),
        GateResult(
            "E8",
            bool(legs) and all(legs.values()),
            ", ".join(f"{leg} {states[ok]}" for leg, ok in legs.items()) or "no leg required",
        ),
        GateResult(
            "E9",
            c.peak_rss_mib <= envelope_mib,
            f"peak {c.peak_rss_mib} MiB of {envelope_mib}",
        ),
    )


def _failed(results: Sequence[GateResult]) -> list[str]:
    return [result.gate for result in results if not result.passed]


def _read_by_r2(metric: str) -> bool:
    return metric in R2_METRICS or metric.startswith(f"{_FAITHFULNESS} ")


def _r2(rows: Sequence[MetricCompare]) -> GateResult:
    return _no_regression("R2", [row for row in rows if _read_by_r2(row.metric)])


def _primaries(rows: Sequence[MetricCompare]) -> dict[str, MetricCompare]:
    """The primary metrics' rows over the whole corpus, by metric."""
    return {
        row.metric: row for row in rows if row.cell == AGGREGATE and row.metric in PRIMARY_METRICS
    }


def _improved(rows: Sequence[MetricCompare]) -> list[str]:
    return [metric for metric, row in _primaries(rows).items() if row.outcome == "improvement"]


def _quality_win(gate: str, rows: Sequence[MetricCompare]) -> GateResult:
    """R3's first way: a primary metric improved over the whole corpus."""
    improved = _improved(rows)
    return GateResult(gate, bool(improved), f"improved: {', '.join(improved) or 'none'}")


def _all_tied(rows: Sequence[MetricCompare]) -> bool:
    """Whether every primary metric is there and each one that gates tied."""
    primaries = _primaries(rows)
    gating = [row for row in primaries.values() if row.outcome != "advisory"]
    return (
        len(primaries) == len(PRIMARY_METRICS)
        and bool(gating)
        and all(row.outcome == "tie" for row in gating)
    )


def _r3(c: ModelEvidence, inc: ModelEvidence, rows: Sequence[MetricCompare]) -> GateResult:
    quality = _quality_win("R3", rows)
    tied = _all_tied(rows)
    faster = c.cpu4_seconds <= SPEED_STEP * inc.cpu4_seconds
    no_larger = c.peak_rss_mib <= inc.peak_rss_mib
    detail = (
        f"{quality.detail}; all tied: {tied}, "
        f"{c.cpu4_seconds:.1f} s against {inc.cpu4_seconds:.1f}, "
        f"peak {c.peak_rss_mib} MiB against {inc.peak_rss_mib}"
    )
    return GateResult("R3", quality.passed or (tied and faster and no_larger), detail)


def _r4(c: ModelEvidence, inc: ModelEvidence) -> GateResult:
    passed = (
        c.size_bytes <= SIZE_CEILING_BYTES
        and c.cpu4_seconds <= SLOWDOWN_CEILING * inc.cpu4_seconds
        and c.peak_rss_mib <= TS_ENVELOPE_MIB
    )
    detail = (
        f"{c.size_bytes} bytes, {c.cpu4_seconds:.1f} s against {inc.cpu4_seconds:.1f}, "
        f"peak {c.peak_rss_mib} MiB"
    )
    return GateResult("R4", passed, detail)


def rules(
    c: ModelEvidence, inc: ModelEvidence, *, required_legs: Collection[str]
) -> tuple[GateResult, ...]:
    """R1 to R4: whether ``c`` may replace the incumbent ``inc`` as the default."""
    rows = _against(c, inc)
    failed = _failed(gates(c, inc, envelope_mib=TS_ENVELOPE_MIB, required_legs=required_legs))
    return (
        GateResult("R1", not failed, f"gates failed: {' '.join(failed) or 'none'}"),
        _r2(rows),
        _r3(c, inc, rows),
        _r4(c, inc),
    )


def _rank_key(c: ModelEvidence, base: ModelEvidence) -> _RankKey:
    """The sort key of a passing candidate, best first; an advisory share says nothing."""
    rows = _against(c, base)
    faithful = _primaries(rows).get(_FAITHFULNESS)
    share = Fraction(-1)
    if faithful is not None and faithful.outcome != "advisory" and faithful.cand[1] > 0:
        share = Fraction(*faithful.cand)
    return -len(_improved(rows)), -share, c.cpu4_seconds, c.peak_rss_mib, c.size_bytes


def _best(
    passing: Sequence[ModelEvidence], base: ModelEvidence
) -> tuple[ModelEvidence, str | None]:
    """The best of ``passing`` against ``base`` and how it won; ``None`` for a full tie."""
    ranked = sorted(passing, key=lambda c: _rank_key(c, base))
    if len(ranked) == 1:
        return ranked[0], "the only challenger passing"
    first, second = ranked[:2]
    pairs = zip(_RANK_STEPS, _rank_key(first, base), _rank_key(second, base), strict=True)
    for step, first_value, second_value in pairs:
        if first_value != second_value:
            return first, f"{first.label} over {second.label} on {step}"
    return first, None


def _checked(evidence: Sequence[ModelEvidence]) -> ModelEvidence:
    """The one incumbent of a well-formed set.

    Raises:
        ValueError: Not exactly one incumbent, several small-machine
            candidates, or two models sharing a label or a catalog id.
    """
    incumbents = [c for c in evidence if c.role == "incumbent"]
    if len(incumbents) != 1:
        msg = f"the evidence needs one incumbent, not {len(incumbents)}"
        raise ValueError(msg)
    if sum(1 for c in evidence if c.role == "t-l") > 1:
        msg = "the evidence has more than one small-machine candidate"
        raise ValueError(msg)
    for what, names in (
        ("label", [c.label for c in evidence]),
        ("catalog id", [catalog_id(c.filename) for c in evidence]),
    ):
        repeated = [name for name, count in Counter(names).items() if count > 1]
        if repeated:
            msg = f"two models share the {what} {repeated[0]!r}"
            raise ValueError(msg)
    return incumbents[0]


def _choose_default(
    evidence: Sequence[ModelEvidence],
    inc: ModelEvidence,
    checks: Mapping[str, Sequence[GateResult]],
) -> tuple[ModelEvidence, str]:
    """The default and the step that chose it."""
    passing = [c for c in evidence if c.role == "t-s" and not _failed(checks[c.label])]
    if not passing:
        return inc, "no challenger passed"
    best, reason = _best(passing, inc)
    if reason is None:
        return inc, "a tie on every step keeps the incumbent"
    return best, reason


def _choose_tl(
    evidence: Sequence[ModelEvidence],
    default: ModelEvidence,
    default_gates: Sequence[GateResult],
    checks: dict[str, tuple[GateResult, ...]],
) -> ModelEvidence | None:
    """The model for small machines, if any; adds the tier's check to ``checks``.

    ``default_gates`` are the default's gates inside the small envelope.
    """
    failed = _failed(default_gates)
    fits = GateResult(
        "T-L",
        not failed,
        f"gates failed as default inside {TL_ENVELOPE_MIB} MiB: {' '.join(failed) or 'none'}",
    )
    checks[default.label] = (*checks[default.label], fits)
    small = next((c for c in evidence if c.role == "t-l"), None)
    if small is None:
        return default if fits.passed else None
    detail = f"{small.cpu4_seconds:.1f} s against the default's {default.cpu4_seconds:.1f}"
    if fits.passed:
        detail = "not needed: the default fits small machines"
    own = GateResult("T-L", not fits.passed and small.cpu4_seconds <= default.cpu4_seconds, detail)
    checks[small.label] = (*checks[small.label], own)
    if fits.passed:
        return default
    return None if _failed(checks[small.label]) else small


def _choose_tg(
    evidence: Sequence[ModelEvidence],
    default: ModelEvidence,
    checks: dict[str, tuple[GateResult, ...]],
    *,
    ships_v: bool,
) -> tuple[ModelEvidence | None, str]:
    """The model for graphics cards and how it won; adds the tier's checks to ``checks``."""
    passing: list[ModelEvidence] = []
    for c in evidence:
        if c.role != "t-g":
            continue
        rows = _against(c, default)
        vram = "not measured" if c.vram_full_mib is None else f"{c.vram_full_mib} MiB"
        tier = GateResult(
            "T-G",
            ships_v and c.vram_full_mib is not None,
            f"graphics library set ships: {ships_v}, graphics memory: {vram}",
        )
        checks[c.label] = (*checks[c.label], tier, _r2(rows), _quality_win("R3(a)", rows))
        if not _failed(checks[c.label]):
            passing.append(c)
    if not passing:
        return None, "none passed"
    best, reason = _best(passing, default)
    return best, reason or "listed first of a full tie"


def _catalog_row(
    c: ModelEvidence, tier: str, *, vram_gb: float | None = None, retired: bool = False
) -> CatalogRow:
    return CatalogRow(
        id=catalog_id(c.filename),
        name=c.name,
        repo_id=c.repo_id,
        filename=c.filename,
        revision=c.revision,
        sha256=c.sha256,
        size_bytes=c.size_bytes,
        license=c.licence_gguf,
        n_ctx=c.n_ctx,
        min_ram_gb=TIER_MIN_RAM_GB[tier],
        min_vram_gb=vram_gb,
        peak_rss_mb=c.peak_rss_mib,
        retired=retired,
    )


def _catalog(
    inc: ModelEvidence, default: ModelEvidence, tl: ModelEvidence | None, tg: ModelEvidence | None
) -> tuple[CatalogRow, ...]:
    """The entries in the order the app looks for a downloaded model."""
    rows = [_catalog_row(default, "t-l" if tl is default else "t-s")]
    if tl is not None and tl is not default:
        rows.append(_catalog_row(tl, "t-l"))
    if tg is not None and tg.vram_full_mib is not None:
        rows.append(_catalog_row(tg, "t-g", vram_gb=min_vram_gb(tg.vram_full_mib)))
    if default is not inc:
        rows.append(_catalog_row(inc, "t-s", retired=True))
    return tuple(rows)


def _cited(label: str, results: Sequence[GateResult]) -> str:
    applied = " ".join(result.gate for result in results)
    return f"{label}: applied {applied}, failed {' '.join(_failed(results)) or 'none'}"


def decide(
    evidence: Sequence[ModelEvidence], *, required_legs: Collection[str], ships_v: bool
) -> Verdict:
    """Choose the default, the small-machine model and the graphics-card model.

    Args:
        evidence: One incumbent and any candidates; the order only settles two
            graphics-card models that tie on every step.
        required_legs: The library-set legs a model must have passed.
        ships_v: Whether the graphics library set ships.

    Raises:
        ValueError: The set is malformed, or a model lacks a comparison a rule
            needs.
    """
    inc = _checked(evidence)
    checks: dict[str, tuple[GateResult, ...]] = {}
    for c in evidence:
        envelope = TL_ENVELOPE_MIB if c.role == "t-l" else TS_ENVELOPE_MIB
        checks[c.label] = gates(c, inc, envelope_mib=envelope, required_legs=required_legs)
        if c.role == "t-s":
            checks[c.label] += rules(c, inc, required_legs=required_legs)

    default, why = _choose_default(evidence, inc, checks)
    small_gates = gates(default, inc, envelope_mib=TL_ENVELOPE_MIB, required_legs=required_legs)
    tl = _choose_tl(evidence, default, small_gates, checks)
    tg, tg_why = _choose_tg(evidence, default, checks, ships_v=ships_v)
    retired = () if default is inc else (inc.label,)
    separate_tl = tl is not None and tl is not default
    parts = (
        f"default {default.label}, {why}",
        f"small machines {tl.label if tl else 'none'}{', needs approval' if separate_tl else ''}",
        f"graphics cards {tg.label if tg else 'none'}, {tg_why}",
        f"retired {' '.join(retired) or 'none'}",
        *(_cited(label, results) for label, results in checks.items()),
    )
    return Verdict(
        default=default.label,
        tl=tl.label if tl else None,
        tg=tg.label if tg else None,
        retired=retired,
        tl_needs_approval=separate_tl,
        checks=checks,
        catalog=_catalog(inc, default, tl, tg),
        decision="; ".join(parts),
    )
