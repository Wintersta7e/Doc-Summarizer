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
    E4 every run gave a summary; no call came back empty or carried a reasoning
       marker.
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

`evidence_from_runs` builds what the rules read from stored results files and a
hand-written manifest. A file that cannot carry its figure (a contended timing,
the wrong library set, another corpus) raises instead of giving a number. So
does one that measured another version of the summarizer: one verdict is about
one pipeline.

The manifest is one JSON object:
    p1_sha, ships_v, required_legs: read by the caller, for `decide` and the record.
    spurious: hard failures a reader found to be the metric's mistake, each with
        label, run (``gpu_full`` or a leg's name), metric, case, seed and a note
        saying why. It clears that one output of that one run, nothing else.
    models: one object per model:
        label, role, name, repo_id, filename, revision, sha256, size_bytes,
            lfs_oid, licence_base, licence_gguf, n_ctx.
        licence_base_url, licence_gguf_url, e3_tail: for the record only.
        e3_template_ok, e3_render_ok: what the render checks showed.
        rss_after_load_mib: only with an n_ctx above `N_CTX_BASE`.
        set_l_case: the case timed on the ``windows-legacy`` leg; optional.
        runs: results files by name:
            gpu_full: the full tier with every layer on the graphics card,
                judged when faithfulness gates anywhere. Every model's file and
                every gpu_full_base by the same judges, or by none.
            gpu_full_base: the same at `N_CTX_BASE`; only with a larger n_ctx.
            cpu4_ref: the smoke tier on the CPU library set, four threads, each
                automatic-language case three times.
            peak: the peak-memory run on the CPU library set, four threads.
            first_gpu: the first run after emptying the driver's cache; optional.
            legs: leg name -> results (a smoke run's file, its Stop included)
                and checks_model (whether the model check passed). A leg's name
                ends in its library set: ``windows-legacy``.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, TypeVar, cast, get_args

from eval import metrics

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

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

# A context above the base needs its own evidence: memory and quality.
N_CTX_BASE: int = 8192
N_CTX_MAX: int = 32768
N_CTX_RSS_CEILING_MIB: int = 5800  # after load, before the first completion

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
    failed_runs: int  # case runs without a summary, over every file but the legs'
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
    too_few: tuple[str, ...] = ()  # primary metrics with too few runs to judge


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
            calls > 0 and empty == 0 and markers == 0 and c.failed_runs == 0,
            f"{calls} calls, {empty} empty, {markers} with markers, "
            f"{c.failed_runs} runs without a summary",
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
    too_few = tuple(
        metric for metric, row in _primaries(rows).items() if row.outcome == "insufficient"
    )
    detail = f"improved: {', '.join(improved) or 'none'}"
    return GateResult(gate, bool(improved), detail, too_few)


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
    passed = quality.passed or (tied and faster and no_larger)
    return GateResult("R3", passed, detail, quality.too_few)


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
    """The ids applied and failed; a failure for want of runs is not one of quality."""
    applied = " ".join(result.gate for result in results)
    failed = " ".join(
        f"{result.gate} (too few runs: {' '.join(result.too_few)})"
        if result.too_few
        else result.gate
        for result in results
        if not result.passed
    )
    return f"{label}: applied {applied}, failed {failed or 'none'}"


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


# --------------------------------------------------------------------------- #
# Evidence from stored results
# --------------------------------------------------------------------------- #

_FULL = "gpu_full"
_FULL_BASE = "gpu_full_base"
_CPU4 = "cpu4_ref"
_PEAK = "peak"
_FIRST_GPU = "first_gpu"
_LEGACY_LEG = "windows-legacy"

_CPU_SET = "cpu"
_CPU_THREADS = 4
_ALL_LAYERS = -1
_MIB = 1024 * 1024
_RERUN = "#"  # opens the case-id suffix of a run made to be compared with an earlier one

_OUTCOMES: Mapping[str, Outcome] = {
    "ok": "tie",
    "regression": "regression",
    "improvement": "improvement",
    "insufficient n": "insufficient",
    "report": "advisory",
    "only in C": "advisory",
}

_T = TypeVar("_T")
_Line = Mapping[str, object]


class VoidEvidenceError(ValueError):
    """The stored results cannot carry a figure the rules need."""


@dataclass(frozen=True)
class RunEvidence:
    """One results file: its header, its lines and each case run's scores."""

    header: _Line
    calls: Sequence[_Line]
    case_runs: Sequence[_Line]
    scores: Sequence[metrics.CaseScore]  # one per case and seed, repetitions left out
    stops: Sequence[_Line]  # one per request stopped on purpose


@dataclass(frozen=True)
class NctxEvidence:
    """What supports a context above `N_CTX_BASE`; both figures ``None`` at the base."""

    n_ctx: int
    rss_after_load_mib: int | None
    base_regressions: int | None


@dataclass(frozen=True, kw_only=True)
class ResourceRecord:
    """One model's time and memory, for the reader; no rule reads it.

    Times and rates are medians over uncontended cold runs. ``wall_s`` and
    ``json_overhead_s`` are keyed ``run:case``; rates and load times by run, so
    the graphics card's and the CPU's figures never merge.
    """

    label: str
    wall_s: Mapping[str, float]
    prompt_tok_s: Mapping[str, float]
    gen_tok_s: Mapping[str, float]
    json_overhead_s: Mapping[str, float]  # wall time that is neither prompt nor generation
    load_s: Mapping[str, float]
    parts: Mapping[str, int]  # case -> parts, at the model's own context
    peak_rss_mib: int
    vram_full_mib: int | None
    first_gpu_s: float | None  # load and first summary with an empty driver cache
    set_l_s: float | None
    n_ctx_evidence: NctxEvidence


@dataclass(frozen=True)
class _Leg:
    run: RunEvidence
    checks_model: bool


@dataclass(frozen=True)
class _Model:
    """One model's manifest entry with the results files it names."""

    label: str
    n_ctx: int
    entry: _Line
    runs: Mapping[str, RunEvidence]
    legs: Mapping[str, _Leg]


def _require(message: str, *, holds: bool) -> None:
    if not holds:
        raise VoidEvidenceError(message)


def _record(value: object) -> _Line | None:
    return cast("_Line", value) if isinstance(value, dict) else None


def _field(where: str, record: _Line, key: str, kind: type[_T]) -> _T:
    """``record[key]``, which must be a ``kind``; a bool is no number."""
    value = record.get(key)
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        msg = f"{where}: {key} is missing or not {kind.__name__}"
        raise VoidEvidenceError(msg)
    return value


def _objects(where: str, record: _Line, key: str) -> list[_Line]:
    entries = [_record(entry) for entry in cast("list[object]", _field(where, record, key, list))]
    _require(f"{where}: {key} holds something other than objects", holds=None not in entries)
    return [entry for entry in entries if entry is not None]


def _stored(where: str, runs: Mapping[str, RunEvidence], record: _Line, key: str) -> RunEvidence:
    """The results file ``record[key]`` names, holding at least one case run."""
    name = _field(where, record, key, str)
    run = runs.get(name)
    if run is None:
        msg = f"{where}: no results file {name!r}"
        raise VoidEvidenceError(msg)
    _require(f"{where}: {name} holds no case run", holds=bool(run.case_runs and run.scores))
    return run


def _model(entry: _Line, runs: Mapping[str, RunEvidence]) -> _Model:
    label = _field("a model", entry, "label", str)
    files = cast("_Line", _field(label, entry, "runs", dict))
    named = {key: _stored(f"{label} {key}", runs, files, key) for key in (_FULL, _CPU4, _PEAK)}
    for key in (_FULL_BASE, _FIRST_GPU):
        if key in files:
            named[key] = _stored(f"{label} {key}", runs, files, key)
    legs: dict[str, _Leg] = {}
    listed = cast("_Line", _field(label, files, "legs", dict))
    for name in listed:
        where = f"{label} {name}"
        leg = cast("_Line", _field(where, listed, name, dict))
        legs[name] = _Leg(
            _stored(where, runs, leg, "results"), _field(where, leg, "checks_model", bool)
        )
    return _Model(label, _field(label, entry, "n_ctx", int), entry, named, legs)


def _same_conditions(what: str, arms: Mapping[str, RunEvidence], fields: Collection[str]) -> None:
    """Refuse arms whose headers lack, or differ in, a field that makes them comparable."""
    first, *_ = arms.values()
    for label, arm in arms.items():
        lacking = [name for name in fields if name not in arm.header]
        _require(f"{what}: {label} lacks {', '.join(lacking)}", holds=not lacking)
        differ = [name for name in fields if arm.header[name] != first.header.get(name)]
        _require(f"{what}: {label} differs in {', '.join(differ)}", holds=not differ)


def _uncontended(where: str, lines: Sequence[_Line]) -> None:
    """Refuse a run beside another model process, or one where nobody could tell."""
    for line in lines:
        case = f"{where}: {line.get('case')} seed {line.get('seed')}"
        _require(f"{case} was contended", holds=line.get("contended") is False)
        contention = _record(line.get("contention")) or {}
        sides = [_record(contention.get("local")) or {}]
        host = _record(contention.get("host"))
        if host is not None:  # null where the machine has no second side
            sides.append(host)
        known = all(isinstance(side.get("count"), int) for side in sides)
        _require(f"{case} may have been contended: a count is unknown", holds=known)


def _library_set(where: str, run: RunEvidence, wanted: str) -> None:
    ran = (_record(run.header.get("native")) or {}).get("set")
    _require(f"{where}: ran on library set {ran}, not {wanted}", holds=ran == wanted)


def _on_four_threads(where: str, run: RunEvidence, n_ctx: int) -> None:
    _library_set(where, run, _CPU_SET)
    for name, wanted in (("threads", _CPU_THREADS), ("n_ctx", n_ctx)):
        ran = run.header.get(name)
        _require(f"{where}: ran with {name} {ran}, not {wanted}", holds=ran == wanted)


def _mib(size_bytes: int) -> int:
    return -(-size_bytes // _MIB)


def _spurious(manifest: _Line) -> dict[tuple[str, str], set[metrics.Flip]]:
    """The failures a reader cleared, by (model label, run name)."""
    cleared: dict[tuple[str, str], set[metrics.Flip]] = {}
    if "spurious" not in manifest:
        return cleared
    for entry in _objects("the manifest", manifest, "spurious"):
        where = f"spurious entry {entry.get('label')} {entry.get('case')} {entry.get('metric')}"
        label, run, metric, case, note = (
            _field(where, entry, key, str) for key in ("label", "run", "metric", "case", "note")
        )
        _require(f"{where}: its note is empty", holds=bool(note.strip()))
        _require(f"{where}: a run without a summary is no metric's mistake", holds=metric != "M0")
        flip = metrics.Flip(case, _field(where, entry, "seed", int), metric)
        cleared.setdefault((label, run), set()).add(flip)
    return cleared


def _cleared(
    scores: Sequence[metrics.CaseScore], flips: Collection[metrics.Flip]
) -> list[metrics.CaseScore]:
    return [
        replace(
            score,
            hard={
                metric: 0 if metrics.Flip(score.case, score.seed, metric) in flips else violations
                for metric, violations in score.hard.items()
            },
        )
        for score in scores
    ]


def _failures(
    model: _Model, run: str, full: Mapping[str, Sequence[metrics.CaseScore]]
) -> set[metrics.Flip]:
    """What a spurious entry for one run of ``model`` may name.

    In the full run, a pass elsewhere that fails here; on a leg, any hard
    failure, since a leg allows none.
    """
    if run in model.legs:
        return {
            metrics.Flip(score.case, score.seed, metric)
            for score in model.legs[run].run.scores
            for metric, violations in score.hard.items()
            if violations
        }
    if run != _FULL:
        return set()
    baselines = [scores for label, scores in full.items() if label != model.label]
    if _FULL_BASE in model.runs:
        baselines.append(model.runs[_FULL_BASE].scores)
    raw = model.runs[_FULL].scores
    return {flip for base in baselines for flip in metrics.verdict(base, raw).regressions}


def _refuse_stale(
    models: Sequence[_Model],
    spurious: Mapping[tuple[str, str], set[metrics.Flip]],
    full: Mapping[str, Sequence[metrics.CaseScore]],
) -> None:
    """Refuse a spurious entry that names no failure: it was written for other results."""
    by_label = {model.label: model for model in models}
    for (label, run), flips in spurious.items():
        model = by_label.get(label)
        found = _failures(model, run, full) if model is not None else set[metrics.Flip]()
        stale = [f"{flip.case} seed {flip.seed} {flip.metric}" for flip in flips - found]
        _require(f"spurious: {label} {run} has no failure {', '.join(stale)}", holds=not stale)


def _counts(share: float | None, n: int) -> tuple[int, int]:
    return (0 if share is None else round(share * n), n)


def _compare_row(row: metrics.VerdictRow) -> MetricCompare:
    outcome = _OUTCOMES.get(row.status)
    if outcome is None:
        msg = f"a comparison row has the unknown status {row.status!r}"
        raise VoidEvidenceError(msg)
    base, cand = _counts(row.p_b, row.n_b), _counts(row.p_c, row.n_c)
    return MetricCompare(row.metric, row.scope, outcome, base, cand)


def _lost_run(score: metrics.CaseScore, scope: str) -> list[MetricCompare]:
    """A case run only the baseline has, as a regression of everything it measured there."""
    measured = {metric: (int(violations == 0), 1) for metric, violations in score.hard.items()}
    return [
        MetricCompare(metric, scope, "regression", base, (0, 0))
        for metric, base in (measured | score.proportion).items()
    ]


def _aggregate_row(metric: str, cells: Sequence[MetricCompare]) -> MetricCompare:
    """``metric`` summed over its gating cells, judged by the comparison's own noise band."""
    if metric == _FAITHFULNESS and not cells:
        return MetricCompare(metric, AGGREGATE, "advisory", (0, 0), (0, 0))
    (num_b, n_b), (num_c, n_c) = (
        (sum(num for num, _ in arm), sum(n for _, n in arm))
        for arm in ([row.base for row in cells], [row.cand for row in cells])
    )
    outcome: Outcome = "insufficient"
    if min(n_b, n_c) >= metrics.MIN_CELL_N:
        p_b, p_c = num_b / n_b, num_c / n_c
        delta = metrics.noise_delta(p_b, n_b, p_c, n_c, metrics.AGG_FLOOR)
        outcome = "tie"
        if abs(p_c - p_b) > delta:
            outcome = "improvement" if p_c > p_b else "regression"
    return MetricCompare(metric, AGGREGATE, outcome, (num_b, n_b), (num_c, n_c))


def _aggregates(rows: Sequence[MetricCompare]) -> list[MetricCompare]:
    """The corpus rows of the primary metrics the comparison only gives per cell.

    Faithfulness sums the cells that gate, each scored by its own judge.
    """
    given = set(_primaries(rows))
    cells = [row for row in rows if row.cell != AGGREGATE and row.outcome != "advisory"]
    return [
        _aggregate_row(
            metric,
            [
                row
                for row in cells
                if row.metric == metric
                or (metric == _FAITHFULNESS and row.metric.startswith(f"{_FAITHFULNESS} "))
            ],
        )
        for metric in PRIMARY_METRICS
        if metric not in given
    ]


def _compare_rows(
    base: Sequence[metrics.CaseScore],
    cand: Sequence[metrics.CaseScore],
    m9_gating: Mapping[str, str],
) -> tuple[MetricCompare, ...]:
    """Every row of the stored comparison, and the primary metrics over the corpus."""
    by_scope = {f"{score.case} seed {score.seed}": score for score in base}
    paired: list[MetricCompare] = []
    lost: list[MetricCompare] = []
    for row in metrics.verdict(base, cand, m9_gating=m9_gating).rows:
        if row.status == "only in B":
            lost += _lost_run(by_scope[row.scope], row.scope)
        elif row.status != "n/a":
            paired.append(_compare_row(row))
    return (*paired, *_aggregates(paired), *lost)


def _stops_cleanly(where: str, stops: Sequence[_Line]) -> bool:
    """Whether every Stop was prompt and clean; a busy machine excuses none."""
    _require(f"{where}: holds no Stop", holds=bool(stops))
    passed = [
        _field(f"{where} Stop", _record(stop.get("m12c")) or {}, "passed", bool) for stop in stops
    ]
    return all(passed)


def _leg_passes(
    where: str, leg: _Leg, scores: Sequence[metrics.CaseScore], full: Sequence[metrics.CaseScore]
) -> bool:
    """Whether a leg failed no hard metric, stopped cleanly and scored like the graphics card did.

    The two ran on different backends, and maybe different machines, on
    purpose; only the case runs they share are compared.
    """
    banded = [row for row in metrics.verdict(full, scores).rows if row.delta is not None]
    corpus = [row.status for row in banded if row.scope == AGGREGATE]
    _require(f"{where}: shares too little with {_FULL} to compare", holds=bool(corpus))
    clean = not any(violations for score in scores for violations in score.hard.values())
    stopped = _stops_cleanly(where, leg.run.stops)
    return leg.checks_model and clean and stopped and all(status == "ok" for status in corpus)


def _cold(run: RunEvidence) -> dict[str, list[metrics.M11Run]]:
    """Each case's uncontended cold runs, without the re-runs made for another check."""
    lines = [line for line in run.case_runs if _RERUN not in str(line.get("case"))]
    return {case: runs for (case, _), runs in metrics.cold_runs(lines).items()}


def _cpu4_walls(model: _Model) -> dict[str, float]:
    """Each reference case's median wall time on four CPU threads."""
    where, run = f"{model.label} {_CPU4}", model.runs[_CPU4]
    _on_four_threads(where, run, model.n_ctx)
    timed = [
        line
        for line in run.case_runs
        if line.get("seed") == 0 and _RERUN not in str(line.get("case"))
    ]
    _uncontended(where, timed)
    cold = _cold(run)
    walls: dict[str, float] = {}
    for case in dict.fromkeys(str(line.get("case")) for line in timed):
        # The runner repeats only the cases that leave the language to the app.
        automatic = case.partition("@")[0].endswith("/auto")
        needed, got = metrics.SPEED_MIN_RUNS if automatic else 1, cold.get(case, [])
        _require(f"{where}: {case} has {len(got)} of {needed} runs", holds=len(got) >= needed)
        walls[case] = statistics.median(measured.wall_seconds for measured in got)
    return walls


def _peak_mib(model: _Model) -> int:
    where, run = f"{model.label} {_PEAK}", model.runs[_PEAK]
    _on_four_threads(where, run, model.n_ctx)
    _uncontended(where, run.case_runs)
    return _mib(_field(where, run.header, "peak_rss_bytes", int))


def _vram_mib(run: RunEvidence) -> int | None:
    """The most graphics memory a case run used; ``None`` unless every layer was on the card."""
    used = [value for line in run.case_runs if isinstance(value := line.get("vram_used"), int)]
    if not used or run.header.get("n_gpu_layers") != _ALL_LAYERS:
        return None
    return _mib(max(used))


def _n_ctx_evidence(
    model: _Model, scores: Sequence[metrics.CaseScore], m9_gating: Mapping[str, str]
) -> NctxEvidence:
    """What supports the model's context; a larger one is refused without both halves.

    ``scores`` are the full run's, after the reader's clearances.
    """
    label, n_ctx = model.label, model.n_ctx
    ran = model.runs[_FULL].header.get("n_ctx")
    _require(f"{label} {_FULL}: ran with n_ctx {ran}, not {n_ctx}", holds=ran == n_ctx)
    if n_ctx == N_CTX_BASE:
        return NctxEvidence(n_ctx, None, None)
    allowed = N_CTX_BASE < n_ctx <= N_CTX_MAX
    _require(f"{label}: n_ctx {n_ctx} is outside {N_CTX_BASE}..{N_CTX_MAX}", holds=allowed)
    rss = _field(label, model.entry, "rss_after_load_mib", int)
    _require(
        f"{label}: {rss} MiB after load at n_ctx {n_ctx}, over {N_CTX_RSS_CEILING_MIB}",
        holds=rss <= N_CTX_RSS_CEILING_MIB,
    )
    base = model.runs.get(_FULL_BASE)
    if base is None:
        msg = f"{label}: n_ctx {n_ctx} has no {_FULL_BASE} run to compare with"
        raise VoidEvidenceError(msg)
    ran = base.header.get("n_ctx")
    _require(
        f"{label} {_FULL_BASE}: ran with n_ctx {ran}, not {N_CTX_BASE}", holds=ran == N_CTX_BASE
    )
    worse = [
        f"{row.metric} {row.cell}"
        for row in _compare_rows(base.scores, scores, m9_gating)
        if row.outcome == "regression"
    ]
    _require(f"{label}: worse at n_ctx {n_ctx}: {', '.join(worse)}", holds=not worse)
    return NctxEvidence(n_ctx, rss, len(worse))


def _output_counts(model: _Model) -> tuple[tuple[int, int, int], tuple[int, int]]:
    """E4's and E5's counts over the full and the CPU reference run.

    Every raw completion is scored again: the app strips a stray marker before
    it returns the text, so the returned text would hide one.
    """
    runs = [model.runs[_FULL], model.runs[_CPU4]]
    raw = [metrics.m1(str(call.get("content") or "")) for run in runs for call in run.calls]
    scored = [
        _field(f"{model.label} {line.get('case')}", m3a, "violations", int)
        for run in runs
        for line in run.case_runs
        if (m3a := _record((_record(line.get("metrics")) or {}).get("M3a"))) is not None
    ]
    markers = sum(1 for one in raw if one.think_tags)
    return (len(raw), sum(1 for one in raw if one.empty), markers), (len(scored), sum(scored))


def _pins_match(model: _Model) -> bool:
    """Whether every results file the model names loaded the pinned file."""
    pinned = (model.entry.get("sha256"), model.entry.get("size_bytes"))
    runs = [*model.runs.values(), *(leg.run for leg in model.legs.values())]
    return all(
        (run.header.get("model_sha256"), run.header.get("model_size")) == pinned for run in runs
    )


def _seconds(where: str, line: _Line) -> float:
    _uncontended(where, [line])
    measured = metrics.m11(line)
    if measured is None:
        msg = f"{where}: {line.get('case')} has no wall time"
        raise VoidEvidenceError(msg)
    return measured.wall_seconds


def _first_gpu_seconds(model: _Model) -> float | None:
    run = model.runs.get(_FIRST_GPU)
    if run is None:
        return None
    where, first = f"{model.label} {_FIRST_GPU}", run.case_runs[0]
    return _field(where, first, "load_seconds", float) + _seconds(where, first)


def _legacy_seconds(model: _Model) -> float | None:
    if "set_l_case" not in model.entry:
        return None
    case = _field(model.label, model.entry, "set_l_case", str)
    leg = model.legs.get(_LEGACY_LEG)
    lines = [line for line in leg.run.case_runs if line.get("case") == case] if leg else []
    where = f"{model.label} {_LEGACY_LEG}"
    _require(f"{where}: did not run {case}", holds=bool(lines))
    return _seconds(where, lines[0])


def _medians(values: Mapping[str, Sequence[float | None]]) -> dict[str, float]:
    known = {key: [one for one in some if one is not None] for key, some in values.items()}
    return {key: statistics.median(some) for key, some in known.items() if some}


def _resources(model: _Model, n_ctx: NctxEvidence, peak_mib: int) -> ResourceRecord:
    cold = {name: _cold(model.runs[name]) for name in (_FULL, _CPU4)}
    flat = {
        name: [run for runs in by_case.values() for run in runs] for name, by_case in cold.items()
    }
    json_cases = {
        (name, score.case)
        for name in cold
        for score in model.runs[name].scores
        if score.cell[1] == "json"
    }
    return ResourceRecord(
        label=model.label,
        wall_s=_medians(
            {
                f"{name}:{case}": [run.wall_seconds for run in runs]
                for name, by_case in cold.items()
                for case, runs in by_case.items()
            }
        ),
        prompt_tok_s=_medians(
            {name: [run.prompt_rate for run in runs] for name, runs in flat.items()}
        ),
        gen_tok_s=_medians(
            {name: [run.generation_rate for run in runs] for name, runs in flat.items()}
        ),
        json_overhead_s=_medians(
            {
                f"{name}:{case}": [
                    run.wall_seconds - run.prompt_seconds - run.generation_seconds
                    for run in runs
                    if run.prompt_seconds is not None and run.generation_seconds is not None
                ]
                for name, by_case in cold.items()
                for case, runs in by_case.items()
                if (name, case) in json_cases
            }
        ),
        load_s=_medians(
            {name: [run.load_seconds for run in runs[:1]] for name, runs in flat.items()}
        ),
        parts={
            str(line.get("case")): parts
            for line in model.runs[_FULL].case_runs
            if isinstance(parts := line.get("parts"), int)
        },
        peak_rss_mib=peak_mib,
        vram_full_mib=_vram_mib(model.runs[_FULL]),
        first_gpu_s=_first_gpu_seconds(model),
        set_l_s=_legacy_seconds(model),
        n_ctx_evidence=n_ctx,
    )


def _one_pipeline(runs: Mapping[str, RunEvidence]) -> None:
    """Refuse files that measured different summarizer code.

    A different commit alone is no reason: the hash covers every source a result
    depends on. A file scored again keeps the hash of the run that made it.
    """
    hashes = {name: run.header.get("gated_hash") for name, run in runs.items()}
    first = next(iter(hashes))
    for name, measured in hashes.items():
        _require(f"{name}: its header has no gated_hash", holds=isinstance(measured, str))
        _require(
            f"{name}: gated_hash {measured} is not {first}'s {hashes[first]}",
            holds=measured == hashes[first],
        )


def _detection_on(runs: Mapping[str, RunEvidence]) -> None:
    """Refuse a file made with the app's language detection switched off."""
    for name, run in runs.items():
        detect = run.header.get("detect")
        _require(f"{name}: ran with language detection {detect}, not on", holds=detect == "on")


def _check_conditions(
    models: Sequence[_Model], m9_gating: Mapping[str, str], compare_fields: Collection[str]
) -> None:
    """Refuse runs that cannot be compared: between models, and between one's two contexts."""
    for name in (_FULL, _CPU4):
        arms = {model.label: model.runs[name] for model in models}
        _same_conditions(name, arms, compare_fields)
    for model in models:
        arms = {name: model.runs[name] for name in (_FULL, _FULL_BASE) if name in model.runs}
        _same_conditions(f"{model.label} at two contexts", arms, compare_fields)
        unjudged = [name for name, arm in arms.items() if "judged" not in arm.header]
        _require(
            f"{model.label}: faithfulness gates, but {', '.join(unjudged)} was never judged",
            holds=not (m9_gating and unjudged),
        )


def _evidence(
    model: _Model,
    resources: ResourceRecord,
    *,
    compare: Mapping[str, tuple[MetricCompare, ...]],
    e8: Mapping[str, bool],
    cpu4_seconds: float,
) -> ModelEvidence:
    label, entry = model.label, model.entry

    def text(key: str) -> str:
        return _field(label, entry, key, str)

    role = text("role")
    _require(f"{label}: unknown role {role!r}", holds=role in get_args(Role))
    m1, m3a = _output_counts(model)
    return ModelEvidence(
        label=label,
        role=cast("Role", role),
        name=text("name"),
        repo_id=text("repo_id"),
        filename=text("filename"),
        revision=text("revision"),
        sha256=text("sha256"),
        size_bytes=_field(label, entry, "size_bytes", int),
        lfs_oid=text("lfs_oid"),
        licence_base=text("licence_base"),
        licence_gguf=text("licence_gguf"),
        e3_template_ok=_field(label, entry, "e3_template_ok", bool),
        e3_render_ok=_field(label, entry, "e3_render_ok", bool),
        run_pins_match=_pins_match(model),
        m1=m1,
        m3a=m3a,
        failed_runs=sum(
            metrics.m0(line) is not None for run in model.runs.values() for line in run.case_runs
        ),
        e8=e8,
        peak_rss_mib=resources.peak_rss_mib,
        vram_full_mib=resources.vram_full_mib,
        cpu4_seconds=cpu4_seconds,
        n_ctx=model.n_ctx,
        compare=compare,
    )


def evidence_from_runs(
    manifest: Mapping[str, object],
    runs: Mapping[str, RunEvidence],
    *,
    m9_gating: Mapping[str, str],
    compare_fields: Collection[str],
) -> tuple[list[ModelEvidence], dict[str, ResourceRecord]]:
    """Build what `decide` reads about each model of ``manifest``, and its resource record.

    Args:
        manifest: The parsed manifest; its keys are in this module's docstring.
        runs: The results files the manifest names and no other, by those names.
        m9_gating: Each language where faithfulness gates, and its judge's
            sha256; empty when it gates nowhere.
        compare_fields: The header fields two runs must share to be compared.

    Raises:
        VoidEvidenceError: The manifest is malformed, or a file it names cannot
            carry the figure it is named for.
    """
    models = [_model(entry, runs) for entry in _objects("the manifest", manifest, "models")]
    _require("the manifest lists no model", holds=bool(models))
    _one_pipeline(runs)
    _check_conditions(models, m9_gating, compare_fields)
    _detection_on(runs)
    spurious = _spurious(manifest)
    full = {
        model.label: _cleared(model.runs[_FULL].scores, spurious.get((model.label, _FULL), ()))
        for model in models
    }
    _refuse_stale(models, spurious, full)
    walls = {model.label: _cpu4_walls(model) for model in models}
    for label, timed in walls.items():
        same = timed.keys() == walls[models[0].label].keys()
        _require(f"{_CPU4}: {label} timed other cases than {models[0].label}", holds=same)

    evidence: list[ModelEvidence] = []
    records: dict[str, ResourceRecord] = {}
    for model in models:
        label, scores = model.label, full[model.label]
        e8: dict[str, bool] = {}
        for name, leg in model.legs.items():
            where = f"{label} {name}"
            _library_set(where, leg.run, name.rpartition("-")[2])
            leg_scores = _cleared(leg.run.scores, spurious.get((label, name), ()))
            e8[name] = _leg_passes(where, leg, leg_scores, scores)
        n_ctx = _n_ctx_evidence(model, scores, m9_gating)
        records[label] = _resources(model, n_ctx, _peak_mib(model))
        compare = {
            other: _compare_rows(base, scores, m9_gating)
            for other, base in full.items()
            if other != label
        }
        cpu4 = sum(walls[label].values())
        evidence.append(_evidence(model, records[label], compare=compare, e8=e8, cpu4_seconds=cpu4))
    return evidence, records
