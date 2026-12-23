# SPDX-License-Identifier: MIT
"""Tests for ``scripts/eval/verdict.py``: the rules that choose the default model.

Every model, figure and file name here is made up; only the shipped entry's own
file name appears, to hold its catalog id. The stored results are written with the
runner's own writer and read back with its own reader.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from typing import TYPE_CHECKING, cast

import pytest

from docsummarizer import model_manager
from eval import metrics, run, verdict

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

_LOG = logging.getLogger(__name__)

_LEGS = ("cpu-linux", "legacy-windows")
_CELL = "de/prose/single"
_GATES = [f"E{n}" for n in range(1, 10)]
_RULES = [f"R{n}" for n in range(1, 5)]
_COUNTS = {
    "regression": ((80, 100), (40, 100)),
    "improvement": ((70, 100), (95, 100)),
    "tie": ((80, 100), (80, 100)),
    "insufficient": ((4, 5), (4, 5)),
    "advisory": ((80, 100), (80, 100)),
}


def _row(metric: str, outcome: verdict.Outcome, cell: str = "aggregate") -> verdict.MetricCompare:
    base, cand = _COUNTS[outcome]
    return verdict.MetricCompare(metric, cell, outcome, base, cand)


def _compare(*changed: verdict.MetricCompare) -> tuple[verdict.MetricCompare, ...]:
    """Every metric tied, over the aggregate and in one cell, but for ``changed``."""
    rows = {
        (metric, cell): _row(metric, "tie", cell)
        for metric in ("M1", "M2", "M5", "M7", "M8", "M9")
        for cell in ("aggregate", _CELL)
    }
    rows.update({(row.metric, row.cell): row for row in changed})
    return tuple(rows.values())


_BETTER = _compare(_row("M9", "improvement"))


def _ev(label: str, role: verdict.Role, **overrides: object) -> verdict.ModelEvidence:
    """A model that passes everything its role asks, but for ``overrides``."""
    passing = verdict.ModelEvidence(
        label=label,
        role=role,
        name=f"Model {label}",
        repo_id=f"example/{label}",
        filename=f"{label}-Q4_K_M.gguf",
        revision=f"revision-{label}",
        sha256=f"sha-{label}",
        size_bytes=2_500_000_000,
        lfs_oid=f"sha-{label}",
        licence_base="Apache-2.0",
        licence_gguf="Apache-2.0",
        e3_template_ok=True,
        e3_render_ok=True,
        run_pins_match=True,
        m1=(200, 0, 0),
        m3a=(70, 0),
        failed_runs=0,
        e8=dict.fromkeys(_LEGS, True),
        peak_rss_mib=4000 if role == "t-l" else 5700,
        vram_full_mib=7000 if role == "t-g" else None,
        cpu4_seconds=80.0 if role == "t-l" else 100.0,
        n_ctx=8192,
        compare={} if role == "incumbent" else {"inc": _BETTER, "new": _BETTER},
    )
    return dataclasses.replace(passing, **overrides)


_INC = _ev("inc", "incumbent")


def _decide(*models: verdict.ModelEvidence, ships_v: bool = True) -> verdict.Verdict:
    result = verdict.decide(models, required_legs=_LEGS, ships_v=ships_v)
    _LOG.info("%s", result.decision)
    return result


def _failed(results: tuple[verdict.GateResult, ...]) -> list[str]:
    return [result.gate for result in results if not result.passed]


def _gates(model: verdict.ModelEvidence) -> list[str]:
    """The gates ``model`` fails inside the default tier's envelope."""
    return _failed(
        verdict.gates(model, _INC, envelope_mib=verdict.TS_ENVELOPE_MIB, required_legs=_LEGS)
    )


def _rules(model: verdict.ModelEvidence) -> list[str]:
    """The replacement rules ``model`` fails against the incumbent."""
    return _failed(verdict.rules(model, _INC, required_legs=_LEGS))


def test_passing_challenger_replaces_the_incumbent() -> None:
    """A model that passes everything wins, so no other test passes on a stuck rule."""
    new = _ev("new", "t-s")
    result = _decide(_INC, new)
    assert _gates(new) == []
    assert _rules(new) == []
    assert result.default == "new"
    assert result.retired == ("inc",)


@pytest.mark.parametrize(
    ("gate", "overrides"),
    [
        ("E1", {"licence_base": "Custom-Terms", "licence_gguf": "Custom-Terms"}),
        ("E1", {"licence_base": "Custom-Terms"}),
        ("E1", {"licence_gguf": "MIT"}),
        ("E2", {"lfs_oid": "sha-other"}),
        ("E2", {"run_pins_match": False}),
        ("E3", {"e3_template_ok": False}),
        ("E3", {"e3_render_ok": False}),
        ("E8", {"e8": {"cpu-linux": True}}),
        ("E8", {"e8": {"cpu-linux": True, "legacy-windows": False}}),
        ("E9", {"peak_rss_mib": 8193}),
    ],
)
def test_each_gate_rejects_its_own_failure(gate: str, overrides: dict[str, object]) -> None:
    """One failed condition fails one gate; catches a condition dropped from it."""
    model = _ev("new", "t-s", **overrides)
    assert _gates(model) == [gate]
    assert "R1" in _rules(model)
    assert _decide(_INC, model).default == "inc"


def test_e8_with_no_leg_required_fails() -> None:
    """A manifest that lists no leg proves nothing; catches ``all`` over nothing."""
    results = verdict.gates(
        _ev("new", "t-s"), _INC, envelope_mib=verdict.TS_ENVELOPE_MIB, required_legs=()
    )
    assert _failed(results) == ["E8"]


def test_e4_and_e5_have_zero_tolerance() -> None:
    """One marker, one empty call or one hit rejects, and so does measuring nothing.

    Catches a tolerance above zero, and a count of zero read as a pass when no
    call or no output was scored.
    """
    assert _gates(_ev("new", "t-s", m1=(200, 0, 1))) == ["E4"]
    assert _gates(_ev("new", "t-s", m1=(200, 1, 0))) == ["E4"]
    assert _gates(_ev("new", "t-s", m1=(0, 0, 0))) == ["E4"]
    assert _gates(_ev("new", "t-s", failed_runs=1)) == ["E4"]
    assert _gates(_ev("new", "t-s", m3a=(70, 1))) == ["E5"]
    assert _gates(_ev("new", "t-s", m3a=(0, 0))) == ["E5"]


@pytest.mark.parametrize(("gate", "metric"), [("E6", "M5"), ("E7", "M2")])
def test_e6_and_e7_need_a_measured_row(gate: str, metric: str) -> None:
    """A cell regression fails the gate, and so does a metric nothing measured.

    Prose cells carry M5 rows that count no call. Catches a gate satisfied by
    such a row's mere presence.
    """
    regressed = _compare(_row("M9", "improvement"), _row(metric, "regression", _CELL))
    empty = tuple(
        verdict.MetricCompare(metric, row.cell, "insufficient", (0, 0), (0, 0))
        if row.metric == metric
        else row
        for row in _BETTER
    )
    absent = tuple(row for row in _BETTER if row.metric != metric)
    for rows in (regressed, empty, absent):
        assert _gates(_ev("new", "t-s", compare={"inc": rows})) == [gate]
    assert _gates(_INC) == []


def test_cell_regression_blocks_aggregate_gain() -> None:
    """A gain over the whole corpus never buys a regression in one language.

    Catches R2 reading only the aggregate rows.
    """
    rows = _compare(_row("M9", "improvement"), _row("M2", "regression", _CELL))
    new = _ev("new", "t-s", compare={"inc": rows})
    assert "R2" in _rules(new)
    assert "R3" not in _rules(new)
    assert _decide(_INC, new).default == "inc"


@pytest.mark.parametrize(
    "metric",
    [
        *(n for n in (*metrics.HARD_METRICS, *metrics.PROPORTION_METRICS) if n[:3] != "M12"),
        "M9",
        metrics.m9_name("abcdef0123"),
    ],
)
def test_r2_reads_every_gating_metric(metric: str) -> None:
    """A regression in any metric the comparison gates fails R2.

    Catches a hand-written list of names, which misses the two length
    proportions, every per-judge faithfulness row and whatever is added next.
    """
    for cell in ("aggregate", _CELL):
        rows = _compare(_row("M8", "improvement"), _row(metric, "regression", cell))
        assert "R2" in _rules(_ev("new", "t-s", compare={"inc": rows}))


def test_r2_ignores_reproducibility_and_speed() -> None:
    """The M12 family and M11 are printed, never held against a candidate."""
    rows = _compare(
        _row("M9", "improvement"),
        _row("M12a", "regression", _CELL),
        _row("M11", "regression", _CELL),
    )
    assert _rules(_ev("new", "t-s", compare={"inc": rows})) == []


def test_r2_needs_something_to_read() -> None:
    """A comparison without one measured row is no proof that nothing regressed."""
    rows = (
        verdict.MetricCompare("M1", _CELL, "insufficient", (0, 0), (0, 0)),
        _row("M12a", "tie", _CELL),
    )
    assert "R2" in _rules(_ev("new", "t-s", compare={"inc": rows}))


def test_advisory_rows_neither_satisfy_r3a_nor_fail_r2() -> None:
    """An uncalibrated faithfulness figure is printed and decides nothing.

    Its counts here show a large gain, then a large loss. Catches a rule that
    recomputes an outcome from the counts.
    """
    gain = verdict.MetricCompare("M9", "aggregate", "advisory", (40, 100), (95, 100))
    loss = verdict.MetricCompare("M9", _CELL, "advisory", (95, 100), (40, 100))
    new = _ev("new", "t-s", compare={"inc": _compare(gain, loss)})
    assert _rules(new) == ["R3"]


def test_cell_improvement_is_no_quality_win() -> None:
    """R3 asks for a gain over the whole corpus; catches one read from a cell."""
    rows = _compare(_row("M8", "improvement", _CELL), _row("M5", "improvement"))
    assert _rules(_ev("new", "t-s", compare={"inc": rows})) == ["R3"]


def test_r3_speed_path_needs_two_thirds_time_and_lower_peak() -> None:
    """With quality tied, only a clearly faster model that is no larger in memory wins.

    Catches a dropped time or memory clause, and a tie claimed from rows too
    small to compare, absent, or all advisory.
    """
    tied = {"inc": _compare()}
    assert _rules(_ev("new", "t-s", compare=tied, cpu4_seconds=66.0)) == []
    assert _rules(_ev("new", "t-s", compare=tied, cpu4_seconds=68.0)) == ["R3"]
    assert _rules(_ev("new", "t-s", compare=tied, cpu4_seconds=66.0, peak_rss_mib=5701)) == ["R3"]

    one_advisory = _compare(_row("M9", "advisory"))
    assert _rules(_ev("new", "t-s", compare={"inc": one_advisory}, cpu4_seconds=66.0)) == []
    unproven = (
        _compare(_row("M8", "insufficient")),
        tuple(r for r in _compare() if (r.metric, r.cell) != ("M8", "aggregate")),
        _compare(*(_row(metric, "advisory") for metric in verdict.PRIMARY_METRICS)),
    )
    for rows in unproven:
        assert _rules(_ev("new", "t-s", compare={"inc": rows}, cpu4_seconds=66.0)) == ["R3"]


def test_r4_ceilings() -> None:
    """Each ceiling admits its own bound and rejects the next value.

    Catches ``<`` written for ``<=`` and a dropped ceiling.
    """
    at_bounds = _ev("new", "t-s", size_bytes=3_200_000_000, cpu4_seconds=125.0, peak_rss_mib=8192)
    assert _rules(at_bounds) == []
    assert _rules(_ev("new", "t-s", size_bytes=3_200_000_001)) == ["R4"]
    assert _rules(_ev("new", "t-s", cpu4_seconds=126.0)) == ["R4"]
    assert _rules(_ev("new", "t-s", peak_rss_mib=8193)) == ["R1", "R4"]


def _m9_share(supported: int, outcome: verdict.Outcome = "improvement") -> dict[str, object]:
    row = verdict.MetricCompare("M9", "aggregate", outcome, (60, 100), (supported, 100))
    return {"inc": _compare(_row("M8", "improvement"), row)}


@pytest.mark.parametrize(
    ("step", "better", "worse"),
    [
        (
            "primary improvements",
            {"compare": _m9_share(90), "size_bytes": 3_000_000_000},
            {"compare": {"inc": _compare(_row("M8", "improvement"))}, "cpu4_seconds": 50.0},
        ),
        (
            "faithfulness share",
            {"compare": _m9_share(91), "cpu4_seconds": 120.0},
            {"compare": _m9_share(90)},
        ),
        ("CPU time", {"cpu4_seconds": 99.0, "peak_rss_mib": 6000}, {}),
        ("peak memory", {"peak_rss_mib": 5699, "size_bytes": 3_000_000_000}, {}),
        ("file size", {"size_bytes": 2_499_999_999}, {}),
    ],
)
def test_tie_break_order_and_residual_tie_keeps_incumbent(
    step: str, better: dict[str, object], worse: dict[str, object]
) -> None:
    """Each step decides only once the ones before it tie, in either listing order.

    The winner of a step loses a later one, so two swapped steps fail here. A
    tie on every step keeps the incumbent.
    """
    winner, loser = _ev("win", "t-s", **better), _ev("lose", "t-s", **worse)
    for models in ((winner, loser), (loser, winner)):
        result = _decide(_INC, *models)
        assert result.default == "win"
        assert f"win over lose on {step}" in result.decision

    twins = _decide(_INC, _ev("one", "t-s", **better), _ev("two", "t-s", **better))
    assert twins.default == "inc"
    assert twins.retired == ()
    assert "a tie on every step keeps the incumbent" in twins.decision


def test_advisory_faithfulness_never_breaks_a_tie() -> None:
    """An uncalibrated share is skipped, so the next step decides."""
    slow = _ev("slow", "t-s", compare=_m9_share(95, "advisory"), cpu4_seconds=110.0)
    fast = _ev("fast", "t-s", compare=_m9_share(70, "advisory"))
    assert _decide(_INC, slow, fast).default == "fast"


def test_tl_candidate_needs_envelope_and_speed() -> None:
    """The small tier fits its envelope and is no slower than the default.

    Catches a check against the larger envelope, and one against the
    incumbent's time when the default is another model.
    """
    fits = _ev("small", "t-l", peak_rss_mib=4096, cpu4_seconds=100.0)
    result = _decide(_INC, fits)
    assert (result.tl, result.tl_needs_approval) == ("small", True)
    assert [row.min_ram_gb for row in result.catalog] == [14.0, 7.0]

    over = _decide(_INC, dataclasses.replace(fits, peak_rss_mib=4097))
    assert (over.tl, over.tl_needs_approval) == (None, False)
    assert _failed(over.checks["small"]) == ["E9"]

    fast_default = _ev("new", "t-s", cpu4_seconds=99.0)
    slower = _decide(_INC, fast_default, fits)
    assert (slower.default, slower.tl) == ("new", None)
    assert _failed(slower.checks["small"]) == ["T-L"]


def test_default_fitting_tl_takes_the_8gb_claim() -> None:
    """A default inside the small envelope covers small machines itself.

    Catches a second small entry shipped beside it.
    """
    new = _ev("new", "t-s", peak_rss_mib=4096)
    result = _decide(_INC, new, _ev("small", "t-l"))
    assert (result.default, result.tl, result.tl_needs_approval) == ("new", "new", False)
    assert [(row.name, row.min_ram_gb) for row in result.catalog] == [
        ("Model new", 7.0),
        ("Model inc", 14.0),
    ]


def test_failing_incumbent_never_takes_the_8gb_claim() -> None:
    """A default kept for want of a better one still needs every gate for the claim."""
    inc = _ev("inc", "incumbent", peak_rss_mib=4000, m1=(200, 0, 1))
    result = _decide(inc)
    assert (result.default, result.tl) == ("inc", None)
    assert result.catalog[0].min_ram_gb == 14.0


def test_tg_needs_v_and_a_quality_win_over_default() -> None:
    """The graphics-card tier exists only for a better summary than the default's.

    Catches a tier granted for speed, one compared with the retired incumbent,
    and one offered where the graphics library set is not shipped.
    """
    new, big = _ev("new", "t-s"), _ev("big", "t-g")
    shipped = _decide(_INC, new, big)
    assert shipped.tg == "big"
    assert [(row.min_ram_gb, row.min_vram_gb) for row in shipped.catalog] == [
        (14.0, None),
        (14.0, 7.9),
        (14.0, None),
    ]
    assert _decide(_INC, new, big, ships_v=False).tg is None

    fast_only = {"inc": _BETTER, "new": _compare()}
    regressed = {
        "inc": _BETTER,
        "new": _compare(_row("M9", "improvement"), _row("M4", "regression", _CELL)),
    }
    for overrides, failed in (
        ({"compare": fast_only, "cpu4_seconds": 10.0}, "R3(a)"),
        ({"compare": regressed}, "R2"),
        ({"vram_full_mib": None}, "T-G"),
        ({"peak_rss_mib": 8193}, "E9"),
    ):
        dropped = _decide(_INC, new, dataclasses.replace(big, **overrides))
        assert dropped.tg is None
        assert _failed(dropped.checks["big"]) == [failed]


def test_best_tg_wins_against_the_default() -> None:
    """Two passing graphics-card models are ranked by the default's tie-break."""
    slow, fast = _ev("slow", "t-g", cpu4_seconds=300.0), _ev("fast", "t-g", cpu4_seconds=200.0)
    result = _decide(_INC, slow, fast)
    assert result.tg == "fast"
    assert "fast over slow on CPU time" in result.decision


def test_min_vram_gb_rounds_up_to_tenth() -> None:
    """The figure is the measured need plus the margin, never rounded below it.

    Catches ``round``, which would promise 7.8 GiB for 7,000 MiB.
    """
    assert verdict.min_vram_gb(7000) == 7.9
    assert verdict.min_vram_gb(7168) == 8.0
    assert verdict.min_vram_gb(7169) == 8.1


def test_catalog_rows_order_and_retire() -> None:
    """The new default comes first and the replaced one last, its pins unchanged.

    The app loads the first model it finds in this order. Catches a replaced
    default dropped from the catalog, which would strand its users' download.
    """
    models = (_ev("big", "t-g"), _INC, _ev("small", "t-l"), _ev("new", "t-s", n_ctx=16384))
    rows = _decide(*models).catalog
    assert [row.name for row in rows] == ["Model new", "Model small", "Model big", "Model inc"]
    assert [row.retired for row in rows] == [False, False, False, True]
    assert sum(not row.retired for row in rows) <= verdict.MAX_RECOMMENDED
    assert rows[0].n_ctx == 16384
    assert rows[-1] == verdict.CatalogRow(
        id="inc-q4_k_m",
        name="Model inc",
        repo_id="example/inc",
        filename="inc-Q4_K_M.gguf",
        revision="revision-inc",
        sha256="sha-inc",
        size_bytes=2_500_000_000,
        license="Apache-2.0",
        n_ctx=8192,
        min_ram_gb=14.0,
        min_vram_gb=None,
        peak_rss_mb=5700,
        retired=True,
    )


def test_catalog_row_has_the_app_entry_fields() -> None:
    """A row copies into the app's catalog field by field; catches one of them drifting."""
    ours = [field.name for field in dataclasses.fields(verdict.CatalogRow)]
    assert ours == [field.name for field in dataclasses.fields(model_manager.ModelConfig)]


def test_decision_line_cites_every_applied_id() -> None:
    """One line names each model's applied and failed checks and the deciding step.

    Catches a check applied without being cited, and a dropped model whose
    reason is missing.
    """
    result = _decide(
        _INC,
        _ev("new", "t-s"),
        _ev("bad", "t-s", m1=(200, 0, 1), size_bytes=4_000_000_000),
        _ev("small", "t-l", peak_rss_mib=5000),
        _ev("big", "t-g"),
    )
    applied = {
        "inc": _GATES,
        "new": [*_GATES, *_RULES, "T-L"],
        "bad": [*_GATES, *_RULES],
        "small": [*_GATES, "T-L"],
        "big": [*_GATES, "T-G", "R2", "R3(a)"],
    }
    failed = {"inc": "none", "new": "T-L", "bad": "E4 R1 R4", "small": "E9", "big": "none"}
    assert "\n" not in result.decision
    assert {label: [r.gate for r in rows] for label, rows in result.checks.items()} == applied
    for label, ids in applied.items():
        assert f"{label}: applied {' '.join(ids)}, failed {failed[label]}" in result.decision
    assert "default new, the only challenger passing" in result.decision
    assert "retired inc" in result.decision


def test_decision_line_tells_too_few_runs_from_worse_quality() -> None:
    """A model tied but for one unjudged metric fails for want of runs, and the line says so.

    Catches a verdict that sample size decided being read as one quality decided.
    """
    thin = _compare(_row("M8", "insufficient"))
    faster = {"cpu4_seconds": 60.0, "compare": {"inc": thin, "new": thin}}
    result = _decide(_INC, _ev("new", "t-s", **faster), _ev("big", "t-g", compare={"inc": thin}))
    assert result.default == "inc"
    assert "R3 R4, failed R3 (too few runs: M8)" in result.decision
    assert "R3(a), failed R3(a) (too few runs: M8)" in result.decision
    tied = _decide(_INC, _ev("new", "t-s", compare={"inc": _compare()}))
    assert "R3 R4, failed R3;" in f"{tied.decision};"


def test_catalog_id_matches_incumbent_and_pattern() -> None:
    """The shipped entry's id follows from its file name, and a path is refused."""
    name = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
    assert verdict.catalog_id(name) == "qwen3-4b-instruct-2507-q4_k_m"
    assert verdict.catalog_id(name) == model_manager.DEFAULT_MODEL_ID
    for bad in ("", ".gguf", "dir/model.gguf", "-model.gguf", "a b.gguf", "a" * 65 + ".gguf"):
        with pytest.raises(ValueError, match="catalog id"):
            _ = verdict.catalog_id(bad)


@pytest.mark.parametrize(
    ("models", "message"),
    [
        ((), "one incumbent"),
        ((_ev("new", "t-s"),), "one incumbent"),
        ((_INC, _ev("other", "incumbent")), "one incumbent"),
        ((_INC, _ev("a", "t-l"), _ev("b", "t-l")), "small-machine"),
        ((_INC, _ev("a", "t-s"), _ev("a", "t-g")), "label"),
        ((_INC, _ev("a", "t-s", filename="INC-q4_k_m.gguf")), "catalog id"),
        ((_INC, _ev("a", "t-s", compare={})), "no comparison with inc"),
        ((_INC, _ev("a", "t-l", compare={})), "no comparison with inc"),
        ((_INC, _ev("new", "t-s"), _ev("a", "t-g", compare={"inc": _BETTER})), "with new"),
    ],
)
def test_decide_refuses_incomplete_evidence(
    models: tuple[verdict.ModelEvidence, ...], message: str
) -> None:
    """A malformed set raises; catches a verdict reached on what happened to be there."""
    with pytest.raises(ValueError, match=message):
        _ = _decide(*models)


# --------------------------------------------------------------------------- #
# Evidence from stored results
# --------------------------------------------------------------------------- #

_JUDGE = "ab" * 32
_GATING = {"en": _JUDGE}
_FULL_CASES = [f"doc{n:02d}/detailed/auto" for n in range(24)]  # the first half is English
_LEG_CASES = _FULL_CASES[:8]
_SLOW, _FAST, _ONCE = "doc00/brief/auto", "doc01/brief/auto", "doc02/detailed/German"
_QUIET: dict[str, object] = {
    "local": {"count": 0, "unknown": 3, "busy": [], "idle": []},
    "host": None,
}
_GIB = 1024**3
_P1_SHA = "a1" * 20
_PIPELINE = "b2" * 32
# The files whose faithfulness the `wide` campaign compares, the base arm first.
_COMPARED = ("inc-full", "new-full", "new-base")


@dataclasses.dataclass
class _File:
    """One results file before it is written; tests change it in place."""

    header: dict[str, object]
    lines: list[dict[str, object]]
    calls: list[dict[str, object]]
    stops: list[dict[str, object]] = dataclasses.field(default_factory=list)
    m9: list[dict[str, object]] = dataclasses.field(default_factory=list)

    def score(self, case: str, metric: str, value: object) -> None:
        """Replace one metric of one case's runs."""
        for line in self.lines:
            if line["case"] == case:
                cast("dict[str, object]", line["metrics"])[metric] = value

    def drop(self, *cases: str) -> None:
        self.lines = [line for line in self.lines if line["case"] not in cases]


def _line(
    case: str, *, seed: int = 0, repetition: int = 0, wall: float = 10.0, n_ctx: int = 8192
) -> dict[str, object]:
    """A case run that passes everything: a multi-part JSON run, eight of ten citations tight."""
    language = "en" if case < _FULL_CASES[12] else "de"
    return {
        "kind": "case_run",
        "case": case,
        "seed": seed,
        "repetition": repetition,
        "n_ctx": n_ctx,
        "parts": 2,
        "document_chars": 9000,
        "document_tokens": 2400,
        "error": None,
        "result": {},
        "run_stats": {
            "calls": 2,
            "prompt_evaluated": 400,
            "prompt_seconds": 2.0,
            "generated_tokens": 60,
            "generation_seconds": 3.0,
            "wall_seconds": wall,
        },
        "contention": _QUIET,
        "contended": False,
        "load_seconds": 1.5,
        "vram_used": None,
        "metrics": {
            "cell": [language, "json", "multi"],
            "M1": {"violations": 0},
            "M2": {"violations": 0},
            "M3a": {"violations": 0},
            "M4": {"violations": 0},
            "M5": {"ok": 2, "calls": 2},
            "M7": {"tight": 8, "points": 10},
            "M8": {"violations": 0},
        },
    }


def _stop(*reasons: str, machine: str = "clear") -> dict[str, object]:
    """A Stop as a smoke or full run stores it; it failed when it has a reason."""
    return {
        "kind": "stop",
        "case": "stop-prompt",
        "seed": 0,
        "document_tokens": 3100,
        "prompt_polls": 40,
        "polls_at_flag": 1,
        "counting_stats": {"prompt_seconds": 2.0},
        "measurement": {
            "leg": "prompt",
            "latency_s": 0.1,
            "tokens_at_flag": 0,
            "calls_after_flag": 0,
            "after_degraded": False,
            "after_parts_failed": 0,
        },
        "errors": [],
        "m12c": {
            "passed": not reasons,
            "reasons": list(reasons),
            "violations": len(reasons),
            "bound_s": 0.25,
            "machine": machine,
        },
    }


def _file(label: str, lines: list[dict[str, object]], **header: object) -> _File:
    fields: dict[str, object] = {
        "kind": "header",
        "machine_id": "a machine",
        "backend": "cpu",
        "metric_version": metrics.METRIC_VERSION,
        "detect": "on",
        "commit": _P1_SHA,
        "gated_hash": _PIPELINE,
        "corpus_hash": "c" * 64,
        "seeds": [0],
        "cases": sorted({str(line["case"]) for line in lines}),
        "model_sha256": f"sha-{label}",
        "model_size": 2_500_000_000,
        "native": {"set": "cpu"},
        "n_gpu_layers": 0,
        "threads": 4,
        "n_ctx": 8192,
        "peak_rss_bytes": 5 * _GIB + 1,
    }
    call: dict[str, object] = {"kind": "call", "content": "a clean answer", "kwargs": {}}
    return _File({**fields, **header}, lines, [dict(call) for _ in lines], [_stop()])


def _full_file(label: str, n_ctx: int = 8192) -> _File:
    lines = [{**_line(case, n_ctx=n_ctx), "vram_used": 4 * _GIB + 1} for case in _FULL_CASES]
    card: dict[str, object] = {"backend": "gpu:a card", "native": {"set": "vulkan"}}
    return _file(label, lines, **card, n_gpu_layers=-1, n_ctx=n_ctx)


def _cpu4_lines(
    slow: tuple[float, ...] = (10.0, 40.0, 20.0), fast: tuple[float, ...] = (5.0, 7.0, 6.0)
) -> list[dict[str, object]]:
    """Two cases timed three times, one timed once, a warm run and a re-run for another check."""
    timed = [
        _line(case, repetition=n, wall=wall)
        for case, walls in ((_SLOW, slow), (_FAST, fast))
        for n, wall in enumerate(walls)
    ]
    extra = [_line(_SLOW, seed=1, wall=500.0), _line(f"{_SLOW}#m12a", wall=900.0)]
    return [*timed, _line(_ONCE, wall=4.0), *extra]


def _command(eval_dir: Path, manifest: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = run.main(["--eval-dir", str(eval_dir), "--verdict", str(manifest)])
    out = capsys.readouterr().out
    _LOG.info("--verdict -> %s\n%s", code, out)
    return code, out


def _records(eval_dir: Path) -> list[Path]:
    return list((eval_dir / "results").glob("*-verdict-*.json"))


@dataclasses.dataclass
class _Campaign:
    """A manifest and the results files it names, all passing until a test changes one."""

    models: dict[str, dict[str, object]] = dataclasses.field(default_factory=dict)
    files: dict[str, _File] = dataclasses.field(default_factory=dict)
    spurious: list[dict[str, object]] = dataclasses.field(default_factory=list)
    gating: dict[str, str] = dataclasses.field(default_factory=dict)

    def add(self, label: str, role: verdict.Role) -> None:
        self.files |= {
            f"{label}-full": _full_file(label),
            f"{label}-cpu4": _file(label, _cpu4_lines()),
            f"{label}-peak": _file(label, [_line(_SLOW)]),
            f"{label}-legacy": _file(
                label, [_line(case) for case in _LEG_CASES], native={"set": "legacy"}
            ),
        }
        self.models[label] = {
            "label": label,
            "role": role,
            "name": f"Model {label}",
            "repo_id": f"example/{label}",
            "filename": f"{label}-Q4_K_M.gguf",
            "revision": f"revision-{label}",
            "sha256": f"sha-{label}",
            "size_bytes": 2_500_000_000,
            "lfs_oid": f"sha-{label}",
            "licence_base": "MIT",
            "licence_gguf": "MIT",
            "e3_template_ok": True,
            "e3_render_ok": True,
            "n_ctx": 8192,
            "runs": {
                "gpu_full": f"{label}-full",
                "cpu4_ref": f"{label}-cpu4",
                "peak": f"{label}-peak",
                "legs": {"windows-legacy": {"results": f"{label}-legacy", "checks_model": True}},
            },
        }

    def runs_of(self, label: str) -> dict[str, object]:
        return cast("dict[str, object]", self.models[label]["runs"])

    def judge(self, supported: Mapping[str, int]) -> None:
        """Give every full-run case ten judged claims, ``supported[label]`` of them backed."""
        self.gating = dict(_GATING)
        for label, count in supported.items():
            file = self.files[f"{label}-full"]
            file.header["judged"] = {}
            file.m9 = [
                {
                    "kind": "m9",
                    "case": case,
                    "seed": 0,
                    "judge": _JUDGE,
                    "supported": count,
                    "judged": 10,
                }
                for case in _FULL_CASES
            ]

    def clear(self, case: str, metric: str, run_name: str = "gpu_full", note: str = "read") -> None:
        """List one failure of the candidate as the metric's mistake."""
        self.spurious.append(
            {
                "label": "new",
                "run": run_name,
                "metric": metric,
                "case": case,
                "seed": 0,
                "note": note,
            }
        )

    def write(self, folder: Path) -> None:
        """Write every file with the runner's own writer."""
        folder.mkdir(parents=True, exist_ok=True)
        for name, file in self.files.items():
            with (folder / name).open("w", encoding="utf-8") as fh:
                for record in (file.header, *file.calls, *file.lines, *file.stops, *file.m9):
                    run.write_line(fh, record)

    def command(
        self, eval_dir: Path, capsys: pytest.CaptureFixture[str], **terms: object
    ) -> tuple[int, str]:
        """Write the campaign as an eval folder and run the command on it."""
        self.write(eval_dir / "results")
        manifest = {
            "p1_sha": _P1_SHA,
            "ships_v": False,
            "required_legs": ["windows-legacy"],
            "spurious": self.spurious,
            "models": list(self.models.values()),
            **terms,
        }
        path = eval_dir / "manifest.json"
        _ = path.write_text(json.dumps(manifest), encoding="utf-8")
        return _command(eval_dir, path, capsys)

    def read(
        self, folder: Path
    ) -> tuple[dict[str, verdict.ModelEvidence], dict[str, verdict.ResourceRecord]]:
        """Write every file, read each back and build the evidence, by label."""
        self.write(folder)
        stored: dict[str, verdict.RunEvidence] = {}
        for name in self.files:
            results = run.read_results(folder / name)
            stored[name] = verdict.RunEvidence(
                results.header,
                results.calls,
                results.case_runs,
                run._case_scores(results.case_runs, results.m9),
                results.stops,
            )
        evidence, records = verdict.evidence_from_runs(
            {"models": list(self.models.values()), "spurious": self.spurious},
            stored,
            m9_gating=self.gating,
            compare_fields=run.COMPARE_FIELDS,
        )
        _LOG.info("%s\n%s", evidence, records)
        return {one.label: one for one in evidence}, records


@pytest.fixture
def campaign() -> _Campaign:
    """An incumbent and one challenger with equal, passing results."""
    made = _Campaign()
    made.add("inc", "incumbent")
    made.add("new", "t-s")
    return made


def _rows(model: verdict.ModelEvidence, metric: str, cell: str) -> list[verdict.MetricCompare]:
    return [row for row in model.compare["inc"] if (row.metric, row.cell) == (metric, cell)]


def _outcomes(model: verdict.ModelEvidence) -> dict[str, str]:
    """The outcome of each primary metric over the corpus."""
    return {
        row.metric: row.outcome
        for row in model.compare["inc"]
        if row.cell == verdict.AGGREGATE and row.metric in verdict.PRIMARY_METRICS
    }


def test_clean_results_pass_every_gate(campaign: _Campaign, tmp_path: Path) -> None:
    """Equal clean runs give passing evidence and four aggregate rows, so voids are not stuck on.

    An equal model ties everywhere and is no faster: only the quality-or-speed rule fails.
    """
    models, _ = campaign.read(tmp_path)
    new, inc = models["new"], models["inc"]
    legs = ("windows-legacy",)
    gates = verdict.gates(new, inc, envelope_mib=verdict.TS_ENVELOPE_MIB, required_legs=legs)
    assert _failed(gates) == []
    assert _failed(verdict.rules(new, inc, required_legs=legs)) == ["R3"]
    assert _outcomes(new) == {"M9": "advisory", "M8": "tie", "M7": "tie", "M2": "tie"}
    result = verdict.decide([inc, new], required_legs=legs, ships_v=False)
    assert result.default == "inc"


def test_e4_counts_think_markers_in_raw_calls(campaign: _Campaign, tmp_path: Path) -> None:
    """A marker or an empty answer in one raw call counts though the returned text is clean.

    Catches scoring the returned text, and reading only one of the two runs.
    """
    calls = len(_FULL_CASES) + len(_cpu4_lines())
    assert campaign.read(tmp_path)[0]["new"].m1 == (calls, 0, 0)
    campaign.files["new-full"].calls[3]["content"] = "plan </think> answer"
    campaign.files["new-cpu4"].calls[0]["content"] = "  "
    assert campaign.read(tmp_path)[0]["new"].m1 == (calls, 1, 1)


def test_e5_counts_scored_outputs_and_hits(campaign: _Campaign, tmp_path: Path) -> None:
    """Openers count over every stored output; an output with no phrase list is not scored."""
    campaign.files["new-full"].score(_FULL_CASES[0], "M3a", None)
    campaign.files["new-full"].score(_FULL_CASES[1], "M3a", {"violations": 1})
    outputs = len(_FULL_CASES) + len(_cpu4_lines())
    assert campaign.read(tmp_path)[0]["new"].m3a == (outputs - 1, 1)


@pytest.mark.parametrize("name", ["new-cpu4", "new-peak"])
@pytest.mark.parametrize(
    "changed",
    [
        {"contended": True},
        {"contention": {**_QUIET, "host": {"count": None}}},
        {"contention": {**_QUIET, "local": {"count": None}}},
        {"contention": None},
    ],
)
def test_contended_cpu4_run_voids_evidence(
    campaign: _Campaign, tmp_path: Path, name: str, changed: dict[str, object]
) -> None:
    """A timed or peak run beside another model process, or an uncounted one, is void.

    Catches a dropped contention check, and an unknown count read as zero.
    """
    campaign.files[name].lines[0].update(changed)
    with pytest.raises(verdict.VoidEvidenceError, match=rf"{_SLOW} seed 0 .*contended"):
        _ = campaign.read(tmp_path)


def test_contention_outside_the_timed_runs_is_no_void(campaign: _Campaign, tmp_path: Path) -> None:
    """A contended warm run or re-run is never timed, and an idle counted host is known."""
    lines = campaign.files["new-cpu4"].lines
    lines[-1]["contended"] = lines[-2]["contended"] = True
    lines[0]["contention"] = {**_QUIET, "host": {"count": 0}}
    assert campaign.read(tmp_path)[0]["new"].cpu4_seconds == pytest.approx(30.0)


def test_cpu4_time_is_sum_of_cold_medians(campaign: _Campaign, tmp_path: Path) -> None:
    """Medians 20 and 6 and a single 4 s run add up to 30 s, beside a warm run and a re-run.

    Catches a mean, a warm run or a re-run counted, and a case dropped for running once.
    """
    assert campaign.read(tmp_path)[0]["new"].cpu4_seconds == pytest.approx(30.0)


@pytest.mark.parametrize("stats", ["missing line", "no stats"])
def test_missing_repetition_voids_evidence(campaign: _Campaign, tmp_path: Path, stats: str) -> None:
    """Two of three repetitions are no median; catches a time built on what finished."""
    lines = campaign.files["new-cpu4"].lines
    if stats == "missing line":
        del lines[1]
    else:
        lines[1]["run_stats"] = None
    with pytest.raises(verdict.VoidEvidenceError, match=f"{_SLOW} has 2 of 3 runs"):
        _ = campaign.read(tmp_path)


def test_cpu4_runs_must_time_the_same_cases(campaign: _Campaign, tmp_path: Path) -> None:
    """A model whose file lost a case is not faster; catches comparing sums of unlike cases."""
    file = campaign.files["new-cpu4"]
    file.drop(_ONCE)
    with pytest.raises(verdict.VoidEvidenceError, match="new timed other cases than inc"):
        _ = campaign.read(tmp_path)


@pytest.mark.parametrize("name", ["new-full", "new-legacy"])
@pytest.mark.parametrize("field", ["model_sha256", "model_size"])
def test_run_pins_mismatch_fails_e2(
    campaign: _Campaign, tmp_path: Path, name: str, field: str
) -> None:
    """One run of another file, a leg's included, breaks the pin; catches checking one run."""
    assert campaign.read(tmp_path)[0]["new"].run_pins_match
    campaign.files[name].header[field] = "another"
    models, _ = campaign.read(tmp_path)
    assert not models["new"].run_pins_match
    assert "E2" in _failed(
        verdict.gates(models["new"], models["inc"], envelope_mib=8192, required_legs=())
    )


def test_cell_missing_in_candidate_is_a_regression(campaign: _Campaign, tmp_path: Path) -> None:
    """A case run the candidate lost regresses every metric the incumbent measured there.

    Catches a lost run left out of the comparison: the rest would tie. A run only
    the candidate has is shown and decides nothing.
    """
    lost, extra = _FULL_CASES[20], _FULL_CASES[21]
    campaign.files["new-full"].drop(lost)
    campaign.files["inc-full"].drop(extra)
    models, _ = campaign.read(tmp_path)
    new = models["new"]
    worse = {row.metric for row in new.compare["inc"] if row.outcome == "regression"}
    assert worse == {"M0", "M1", "M2", "M3a", "M4", "M5", "M7", "M8"}
    assert _rows(new, "M2", f"{lost} seed 0")[0].cand == (0, 0)
    assert _rows(new, "case run", f"{extra} seed 0")[0].outcome == "advisory"
    assert _outcomes(new)["M2"] == "tie"  # the corpus row reads paired runs only
    failed = _failed(
        verdict.gates(new, models["inc"], envelope_mib=8192, required_legs=["windows-legacy"])
    )
    assert failed == ["E6", "E7"]


@pytest.mark.parametrize("name", ["new-full", "new-cpu4", "new-peak", "new-legacy"])
def test_a_run_without_a_summary_fails_its_model(
    campaign: _Campaign, tmp_path: Path, name: str
) -> None:
    """A crash in any file a model is judged by fails it, also where the incumbent crashed too.

    Catches a crash read as an absent score, a peak taken from a run that never
    finished, and a reader's note excusing one.
    """
    case = str(campaign.files[name].lines[0]["case"])
    for label in ("inc", "new"):
        file = campaign.files[name.replace("new", label)]
        file.lines[0]["error"] = "RuntimeError: x"
    models, _ = campaign.read(tmp_path)
    failed = _failed(
        verdict.gates(
            models["new"], models["inc"], envelope_mib=8192, required_legs=["windows-legacy"]
        )
    )
    assert failed == ["E8" if name == "new-legacy" else "E4"]
    campaign.clear(case, "M0", "windows-legacy" if name == "new-legacy" else "gpu_full")
    with pytest.raises(verdict.VoidEvidenceError, match="no metric's mistake"):
        _ = campaign.read(tmp_path)


@pytest.mark.parametrize("name", ["inc-full", "new-peak", "new-legacy"])
@pytest.mark.parametrize("detect", ["none", None])
def test_a_run_without_language_detection_is_void(
    campaign: _Campaign, tmp_path: Path, name: str, detect: str | None
) -> None:
    """The app always detects the language, so a run without it measured something else."""
    for file in campaign.files.values() if name == "inc-full" else [campaign.files[name]]:
        file.header["detect"] = detect
    with pytest.raises(verdict.VoidEvidenceError, match=f"language detection {detect}, not on"):
        _ = campaign.read(tmp_path)


def test_verdict_command_refuses_scores_of_another_metric_version(
    campaign: _Campaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Files of one older version agree with each other; catches a verdict on old scores."""
    for file in campaign.files.values():
        file.header["metric_version"] = metrics.METRIC_VERSION - 1
    code, out = campaign.command(tmp_path, capsys)
    assert code == 2
    assert f"inc-full: scored at metric version {metrics.METRIC_VERSION - 1}" in out
    assert _records(tmp_path) == []


def test_spurious_flip_needs_a_note(campaign: _Campaign, tmp_path: Path) -> None:
    """A failure listed with a reader's note becomes a tie; without the note it raises.

    Catches a clearance nobody explained, and one that changes nothing.
    """
    case = _FULL_CASES[0]
    campaign.files["new-full"].score(case, "M4", {"violations": 1})
    cell = "en/json/multi"
    assert _rows(campaign.read(tmp_path)[0]["new"], "M4", cell)[0].outcome == "regression"
    campaign.clear(case, "M4")
    row = _rows(campaign.read(tmp_path)[0]["new"], "M4", cell)[0]
    assert (row.outcome, row.cand) == ("tie", (12, 12))
    campaign.spurious[0]["note"] = "  "
    with pytest.raises(verdict.VoidEvidenceError, match="note is empty"):
        _ = campaign.read(tmp_path)
    del campaign.spurious[0]["note"]
    with pytest.raises(verdict.VoidEvidenceError, match="note is missing"):
        _ = campaign.read(tmp_path)


@pytest.mark.parametrize(
    ("case", "metric", "run_name"),
    [
        (_FULL_CASES[1], "M4", "gpu_full"),
        (_FULL_CASES[0], "M2", "gpu_full"),
        (_FULL_CASES[0], "M4", "windows-legacy"),
        (_FULL_CASES[0], "M4", "cpu4_ref"),
    ],
)
def test_stale_spurious_entry_is_refused(
    campaign: _Campaign, tmp_path: Path, case: str, metric: str, run_name: str
) -> None:
    """An entry naming no failure of that run raises; catches a list kept from older results."""
    campaign.files["new-full"].score(_FULL_CASES[0], "M4", {"violations": 1})
    campaign.clear(case, metric, run_name)
    with pytest.raises(verdict.VoidEvidenceError, match=f"new {run_name} has no failure {case}"):
        _ = campaign.read(tmp_path)


def test_clearance_covers_one_run_only(campaign: _Campaign, tmp_path: Path) -> None:
    """A note about the full run's output says nothing about the same case on a leg.

    Catches one reader's note excusing an output nobody read.
    """
    case = _LEG_CASES[0]
    for name in ("new-full", "new-legacy"):
        campaign.files[name].score(case, "M4", {"violations": 1})
    campaign.clear(case, "M4")
    assert campaign.read(tmp_path)[0]["new"].e8 == {"windows-legacy": False}
    campaign.clear(case, "M4", "windows-legacy")
    assert campaign.read(tmp_path)[0]["new"].e8 == {"windows-legacy": True}


def test_e8_leg_outside_noise_fails(campaign: _Campaign, tmp_path: Path) -> None:
    """A leg fails on a score outside the noise band, a hard failure or a failed model check.

    Its other backend and machine are no reason: the leg exists to cross them.
    Catches a leg judged by its hard metrics alone.
    """
    leg = campaign.files["new-legacy"]
    leg.header |= {"backend": "cpu", "machine_id": "another machine"}
    assert campaign.read(tmp_path)[0]["new"].e8 == {"windows-legacy": True}
    for case in _LEG_CASES:
        leg.score(case, "M7", {"tight": 4, "points": 10})
    assert campaign.read(tmp_path)[0]["new"].e8 == {"windows-legacy": False}
    campaign.files["new-legacy"] = _file(
        "new", [_line(case) for case in _LEG_CASES], native={"set": "legacy"}
    )
    campaign.files["new-legacy"].score(_LEG_CASES[0], "M1", {"violations": 1})
    assert campaign.read(tmp_path)[0]["new"].e8 == {"windows-legacy": False}
    campaign.files["new-legacy"].score(_LEG_CASES[0], "M1", {"violations": 0})
    campaign.runs_of("new")["legs"] = {
        "windows-legacy": {"results": "new-legacy", "checks_model": False}
    }
    assert campaign.read(tmp_path)[0]["new"].e8 == {"windows-legacy": False}


def test_e8_leg_must_run_its_own_library_set(campaign: _Campaign, tmp_path: Path) -> None:
    """A legacy leg run on the plain CPU set proves nothing about old machines."""
    campaign.files["new-legacy"].header["native"] = {"set": "cpu"}
    with pytest.raises(verdict.VoidEvidenceError, match="library set cpu, not legacy"):
        _ = campaign.read(tmp_path)


def test_e8_leg_sharing_no_case_is_void(campaign: _Campaign, tmp_path: Path) -> None:
    """A leg with nothing to compare is no pass; catches an empty comparison read as clean."""
    campaign.files["new-legacy"].lines = [_line("other/detailed/auto")]
    with pytest.raises(verdict.VoidEvidenceError, match="shares too little"):
        _ = campaign.read(tmp_path)


@pytest.mark.parametrize("machine", ["clear", "contended", "unknown"])
def test_e8_leg_with_a_failed_stop_fails(campaign: _Campaign, tmp_path: Path, machine: str) -> None:
    """A Stop that broke a condition fails its leg, whatever else the machine was doing.

    Catches a leg judged by its case runs alone, one good Stop covering a bad
    one, and a busy machine read as an excuse.
    """
    campaign.files["new-legacy"].stops = [_stop("latency", machine=machine), _stop()]
    assert campaign.read(tmp_path)[0]["new"].e8 == {"windows-legacy": False}
    campaign.files["new-legacy"].stops = [_stop(machine=machine)]
    assert campaign.read(tmp_path)[0]["new"].e8 == {"windows-legacy": True}


def test_e8_leg_without_a_stop_is_void(campaign: _Campaign, tmp_path: Path) -> None:
    """A leg that never stopped a request proves nothing about Stop; catches it read as clean."""
    campaign.files["new-legacy"].stops = []
    with pytest.raises(verdict.VoidEvidenceError, match="new windows-legacy: holds no Stop"):
        _ = campaign.read(tmp_path)
    campaign.files["new-legacy"].stops = [{"kind": "stop", "m12c": None}]
    with pytest.raises(verdict.VoidEvidenceError, match="legacy Stop: passed is missing"):
        _ = campaign.read(tmp_path)


def test_failed_stop_of_a_full_run_decides_nothing(wide: _Campaign, tmp_path: Path) -> None:
    """The comparison rules leave Stop out: a failed one is shown, and costs a model nothing."""
    wide.files["new-full"].stops = [_stop("latency")]
    models, records = wide.read(tmp_path)
    assert records["new"].n_ctx_evidence.base_regressions == 0
    worse = [row for row in models["new"].compare["inc"] if row.outcome == "regression"]
    assert worse == []


@pytest.mark.parametrize("name", ["new-full", "new-cpu4", "new-peak", "new-legacy"])
def test_runs_of_another_pipeline_are_void(campaign: _Campaign, tmp_path: Path, name: str) -> None:
    """Every file, a leg's included, must have measured the same summarizer code.

    Another commit, or a later tree that scored the file again, is no reason: only
    the hash says what ran. Catches a check that reads the full runs alone.
    """
    header = campaign.files[name].header
    header |= {"commit": "c3" * 20, "scored_by": {"gated_hash": "d4" * 32}}
    assert set(campaign.read(tmp_path)[0]) == {"inc", "new"}
    header["gated_hash"] = "d4" * 32
    with pytest.raises(verdict.VoidEvidenceError, match=f"{name}: gated_hash d4d4.* is not inc-"):
        _ = campaign.read(tmp_path)
    del header["gated_hash"]
    with pytest.raises(verdict.VoidEvidenceError, match=f"{name}: its header has no gated_hash"):
        _ = campaign.read(tmp_path)


@pytest.mark.parametrize("name", ["new-peak", "new-cpu4"])
@pytest.mark.parametrize(
    ("header", "message"),
    [
        ({"native": {"set": "vulkan"}}, "library set vulkan, not cpu"),
        ({"native": None}, "library set None, not cpu"),
        ({"threads": 8}, "threads 8, not 4"),
        ({"n_ctx": 4096}, "n_ctx 4096, not 8192"),
    ],
)
def test_peak_run_must_be_cpu_set_at_model_n_ctx(
    campaign: _Campaign, tmp_path: Path, name: str, header: dict[str, object], message: str
) -> None:
    """Peak and time count only on the CPU set, four threads, at the entry's own context.

    Catches a peak measured at a smaller context than the catalog ships.
    """
    campaign.files[name].header |= header
    with pytest.raises(verdict.VoidEvidenceError, match=message):
        _ = campaign.read(tmp_path)


def test_peak_and_graphics_memory_round_up(campaign: _Campaign, tmp_path: Path) -> None:
    """One byte over is one MiB more; graphics memory counts only with every layer on the card."""
    new = campaign.read(tmp_path)[0]["new"]
    assert (new.peak_rss_mib, new.vram_full_mib) == (5121, 4097)
    campaign.files["new-full"].header["n_gpu_layers"] = 20
    assert campaign.read(tmp_path)[0]["new"].vram_full_mib is None


@pytest.fixture
def wide(campaign: _Campaign) -> _Campaign:
    """The challenger proposes a 16384 context, with both halves of its evidence."""
    campaign.models["new"] |= {"n_ctx": 16384, "rss_after_load_mib": 5800}
    campaign.runs_of("new")["gpu_full_base"] = "new-base"
    campaign.files["new-base"] = _full_file("new")
    campaign.files["new-full"] = _full_file("new", 16384)
    for name in ("new-cpu4", "new-peak"):
        campaign.files[name].header["n_ctx"] = 16384
    return campaign


def test_n_ctx_above_base_needs_rss_and_no_regression(wide: _Campaign, tmp_path: Path) -> None:
    """A larger context needs its memory under the ceiling and a clean run against the base.

    Catches ``<`` for ``<=`` at the ceiling, a check that reads only the memory,
    and an unbounded value.
    """
    _, records = wide.read(tmp_path)
    assert records["new"].n_ctx_evidence == verdict.NctxEvidence(16384, 5800, 0)

    wide.models["new"]["rss_after_load_mib"] = 5801
    with pytest.raises(verdict.VoidEvidenceError, match="5801 MiB after load"):
        _ = wide.read(tmp_path)
    del wide.models["new"]["rss_after_load_mib"]
    with pytest.raises(verdict.VoidEvidenceError, match="new: rss_after_load_mib is missing"):
        _ = wide.read(tmp_path)
    wide.models["new"]["rss_after_load_mib"] = 5800

    wide.files["new-full"].score(_FULL_CASES[0], "M8", {"violations": 1})
    with pytest.raises(verdict.VoidEvidenceError, match="worse at n_ctx 16384: M8 en/json/multi"):
        _ = wide.read(tmp_path)


def test_n_ctx_above_base_needs_the_base_run(wide: _Campaign, tmp_path: Path) -> None:
    """The comparison run must exist and have run at the base context."""
    wide.files["new-base"].header["n_ctx"] = 16384
    with pytest.raises(verdict.VoidEvidenceError, match="gpu_full_base: ran with n_ctx 16384"):
        _ = wide.read(tmp_path)
    del wide.runs_of("new")["gpu_full_base"]
    with pytest.raises(verdict.VoidEvidenceError, match="no gpu_full_base run"):
        _ = wide.read(tmp_path)


@pytest.mark.parametrize("n_ctx", [40960, 4096])
def test_n_ctx_out_of_range_is_void(wide: _Campaign, tmp_path: Path, n_ctx: int) -> None:
    """No evidence admits a context past the largest or below the base."""
    wide.models["new"]["n_ctx"] = n_ctx
    for name in ("new-full", "new-cpu4", "new-peak"):
        wide.files[name].header["n_ctx"] = n_ctx
    with pytest.raises(verdict.VoidEvidenceError, match=f"n_ctx {n_ctx} is outside"):
        _ = wide.read(tmp_path)


def test_n_ctx_base_proposes_nothing(campaign: _Campaign, tmp_path: Path) -> None:
    """The base context needs no evidence, but the full run must have used it."""
    _, records = campaign.read(tmp_path)
    assert records["new"].n_ctx_evidence == verdict.NctxEvidence(8192, None, None)
    campaign.files["new-full"].header["n_ctx"] = 16384
    with pytest.raises(verdict.VoidEvidenceError, match="gpu_full: ran with n_ctx 16384"):
        _ = campaign.read(tmp_path)


@pytest.mark.parametrize("name", ["new-full", "new-cpu4", "new-base"])
@pytest.mark.parametrize("field", run.COMPARE_FIELDS)
def test_runs_measured_differently_are_void(
    wide: _Campaign, tmp_path: Path, name: str, field: str
) -> None:
    """Runs that differ in, or lack, a field that makes them comparable are refused.

    Catches a model that looks better because its corpus or scoring changed.
    """
    wide.files[name].header[field] = "another"
    with pytest.raises(verdict.VoidEvidenceError, match=f"differs in {field}"):
        _ = wide.read(tmp_path)
    del wide.files[name].header[field]
    with pytest.raises(verdict.VoidEvidenceError, match=f"lacks {field}"):
        _ = wide.read(tmp_path)


@pytest.mark.parametrize("metric", ["M2", "M8"])
def test_hard_primary_metric_gets_a_corpus_row(
    campaign: _Campaign, tmp_path: Path, metric: str
) -> None:
    """Passing over measured runs, judged by the corpus noise band, can win or lose.

    Catches a corpus row missing for the metrics the comparison scores per run,
    and one fixed case read as a win.
    """
    failing = {"violations": 1}
    campaign.files["inc-full"].score(_FULL_CASES[0], metric, failing)
    new = campaign.read(tmp_path)[0]["new"]
    assert _outcomes(new)[metric] == "tie"
    for case in _FULL_CASES[:12]:
        campaign.files["inc-full"].score(case, metric, failing)
    models, _ = campaign.read(tmp_path)
    row = _rows(models["new"], metric, "aggregate")[0]
    assert (row.outcome, row.base, row.cand) == ("improvement", (12, 24), (24, 24))
    flipped = [row for row in models["inc"].compare["new"] if row.metric == metric]
    assert {row.cell for row in flipped if row.outcome == "regression"} == {
        "aggregate",
        "en/json/multi",
    }


def test_too_few_runs_give_an_insufficient_corpus_row(campaign: _Campaign, tmp_path: Path) -> None:
    """Below the comparison's own minimum nothing is judged; catches 19 runs read as a tie."""
    for name in ("inc-full", "new-full"):
        for case in _FULL_CASES[metrics.MIN_CELL_N - 1 :]:
            campaign.files[name].score(case, "M8", None)
    models, _ = campaign.read(tmp_path)
    assert _outcomes(models["new"])["M8"] == "insufficient"
    assert _rows(models["new"], "M8", "aggregate")[0].cand == (19, 19)


def test_faithfulness_corpus_row_sums_the_gating_cells(campaign: _Campaign, tmp_path: Path) -> None:
    """Only English gates, so only its twelve cases count, by its own judge.

    Catches a corpus row that adds cells whose language has no accepted judge.
    """
    campaign.judge({"inc": 6, "new": 9})
    models, _ = campaign.read(tmp_path)
    row = _rows(models["new"], "M9", "aggregate")[0]
    assert (row.outcome, row.base, row.cand) == ("improvement", (72, 120), (108, 120))
    campaign.gating = {"fr": _JUDGE}
    assert _outcomes(campaign.read(tmp_path)[0]["new"])["M9"] == "advisory"


@pytest.mark.parametrize("name", ["new-full", "new-base"])
def test_unjudged_run_is_void_when_faithfulness_gates(
    wide: _Campaign, tmp_path: Path, name: str
) -> None:
    """A run never judged cannot hide a faithfulness loss behind too few claims."""
    wide.judge({"inc": 8, "new": 8})
    judged = wide.files["new-full"]
    wide.files["new-base"].header["judged"] = {}
    wide.files["new-base"].m9 = list(judged.m9)
    assert _outcomes(wide.read(tmp_path)[0]["new"])["M9"] == "tie"
    del wide.files[name].header["judged"]
    key = "gpu_full" if name == "new-full" else "gpu_full_base"
    with pytest.raises(verdict.VoidEvidenceError, match=f"{key} was never judged"):
        _ = wide.read(tmp_path)


def test_resource_record_keeps_backends_apart(campaign: _Campaign, tmp_path: Path) -> None:
    """Times, rates and overhead come from the stored counters, per run and case.

    Catches the graphics card's and the CPU's figures merged into one.
    """
    campaign.models["new"]["set_l_case"] = _LEG_CASES[1]
    campaign.runs_of("new")["first_gpu"] = "new-first"
    campaign.files["new-first"] = _file("new", [_line(_SLOW, wall=12.0)])
    for line in campaign.files["new-full"].lines:
        stats = cast("dict[str, object]", line["run_stats"])
        stats |= {"prompt_seconds": 0.5, "generation_seconds": 1.0, "wall_seconds": 2.0}
    _, records = campaign.read(tmp_path)
    new = records["new"]
    assert new.wall_s[f"cpu4_ref:{_SLOW}"] == pytest.approx(20.0)
    assert new.wall_s[f"gpu_full:{_FULL_CASES[0]}"] == pytest.approx(2.0)
    assert new.prompt_tok_s == pytest.approx({"gpu_full": 800.0, "cpu4_ref": 200.0})
    assert new.gen_tok_s == pytest.approx({"gpu_full": 60.0, "cpu4_ref": 20.0})
    assert new.json_overhead_s[f"cpu4_ref:{_SLOW}"] == pytest.approx(15.0)
    assert new.json_overhead_s[f"gpu_full:{_FULL_CASES[0]}"] == pytest.approx(0.5)
    assert new.load_s == pytest.approx({"gpu_full": 1.5, "cpu4_ref": 1.5})
    assert new.parts[_FULL_CASES[0]] == 2
    assert (new.first_gpu_s, new.set_l_s) == pytest.approx((13.5, 10.0))
    assert (records["inc"].first_gpu_s, records["inc"].set_l_s) == (None, None)


def test_named_timing_that_was_never_taken_is_void(campaign: _Campaign, tmp_path: Path) -> None:
    """A case the legacy leg never ran, and a first run without a time, are refused."""
    campaign.models["new"]["set_l_case"] = _FULL_CASES[20]
    with pytest.raises(verdict.VoidEvidenceError, match=f"did not run {_FULL_CASES[20]}"):
        _ = campaign.read(tmp_path)
    del campaign.models["new"]["set_l_case"]
    campaign.runs_of("new")["first_gpu"] = "new-first"
    campaign.files["new-first"] = _file("new", [{**_line(_SLOW), "run_stats": None}])
    with pytest.raises(verdict.VoidEvidenceError, match="has no wall time"):
        _ = campaign.read(tmp_path)
    campaign.files["new-first"] = _file("new", [{**_line(_SLOW), "contended": True}])
    with pytest.raises(verdict.VoidEvidenceError, match=r"new first_gpu: .* was contended"):
        _ = campaign.read(tmp_path)


def test_absent_or_empty_results_file_is_void(campaign: _Campaign, tmp_path: Path) -> None:
    """A file the manifest names must be there and hold a case run."""
    campaign.files["new-peak"].lines = []
    with pytest.raises(verdict.VoidEvidenceError, match="new-peak holds no case run"):
        _ = campaign.read(tmp_path)
    del campaign.files["new-peak"]
    with pytest.raises(verdict.VoidEvidenceError, match="no results file 'new-peak'"):
        _ = campaign.read(tmp_path)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"role": "spare"}, "unknown role 'spare'"),
        ({"e3_render_ok": "yes"}, "e3_render_ok is missing or not bool"),
        ({"size_bytes": True}, "size_bytes is missing or not int"),
        ({"licence_gguf": None}, "licence_gguf is missing or not str"),
    ],
)
def test_malformed_manifest_is_refused(
    campaign: _Campaign, tmp_path: Path, changed: dict[str, object], message: str
) -> None:
    """A wrong or missing manifest value names its model and key; catches a silent default."""
    campaign.models["new"] |= changed
    with pytest.raises(verdict.VoidEvidenceError, match=f"new: {message}"):
        _ = campaign.read(tmp_path)


def test_manifest_without_a_model_is_refused(tmp_path: Path) -> None:
    """An empty list is no evidence; catches it passing for a finished measurement."""
    with pytest.raises(verdict.VoidEvidenceError, match="lists no model"):
        _ = _Campaign().read(tmp_path)


def test_unknown_comparison_status_is_refused() -> None:
    """A status the rules do not know raises; catches a new one read as a tie."""
    row = metrics.VerdictRow("en/json/multi", "M4", 1.0, 5, 1.0, 5, None, "undecided")
    with pytest.raises(verdict.VoidEvidenceError, match="unknown status 'undecided'"):
        _ = verdict._compare_row(row)


# --------------------------------------------------------------------------- #
# The command
# --------------------------------------------------------------------------- #


def test_verdict_command_prints_table_decision_and_writes_record(
    wide: _Campaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A decided verdict exits 0, prints counts, tables, checks and figures, and keeps them.

    Catches a table without both arms' counts, a missing context line, and a
    decision that is printed and never stored.
    """
    code, out = wide.command(tmp_path, capsys)
    lines = out.splitlines()
    assert code == 0
    runs = sum(len(file.lines) for file in wide.files.values())
    assert f"verdict: models=2 cells=2 case_runs={runs}" in lines
    row = next(line for line in lines if line.split()[:2] == ["en/json/multi", "M7"])
    assert row.split()[2:] == ["96/120", "96/120", "tie"]
    row = next(line for line in lines if line.split()[:2] == ["en/stop/prompt", "M12c"])
    assert row.split()[2:] == ["1/1", "1/1", "advisory"]
    assert "table: new against inc" in lines
    assert "table: inc against new" not in lines
    assert any(line.startswith("check new R3: FAIL") for line in lines)
    assert any(line.startswith("check inc E1: pass") for line in lines)
    assert f"resources new wall_s cpu4_ref:{_SLOW}: 20.00" in lines
    assert "resources new peak_rss_mib: 5121" in lines
    assert "n_ctx inc: none above 8192 proposed" in lines
    assert (
        "n_ctx new: 16384; RSS after load 5800 MiB (ceiling 5800); "
        "full at 16384 vs 8192: 0 regressions"
    ) in lines
    assert "T-L: no candidate" in lines
    assert "catalog inc-q4_k_m n_ctx: 8192 absent" in lines
    assert lines[-2].startswith("decision: default inc, ")
    assert lines[-1].startswith("M9 advisory: faithfulness did not gate")

    (path,) = _records(tmp_path)
    record = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
    assert record["p1_sha"] == _P1_SHA
    assert {"commit", "dirty", "gated_hash", "evidence", "resources", "catalog"} <= record.keys()
    assert cast("dict[str, object]", record["manifest"])["models"] == list(wide.models.values())
    assert cast("dict[str, object]", record["verdict"])["decision"] == lines[-2].partition(": ")[2]


def test_verdict_command_shows_a_new_default_beside_every_model(
    campaign: _Campaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A changed default gets its own table; catches one that only reads the old default."""
    for case in _FULL_CASES[:12]:
        campaign.files["inc-full"].score(case, "M8", {"violations": 1})
    code, out = campaign.command(tmp_path, capsys)
    assert code == 0
    assert "decision: default new, " in out
    assert "table: new against inc" in out
    assert "table: inc against new" in out


def test_verdict_command_names_what_the_figures_rest_on(
    campaign: _Campaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Another commit, a reader's clearance and a failed Stop are printed, never swallowed.

    The Stop still fails its leg on a busy machine; the machine is only named.
    """
    campaign.files["new-cpu4"].header["commit"] = "c3" * 20
    campaign.files["new-legacy"].stops = [_stop("latency", machine="contended")]
    campaign.files["new-full"].stops = [_stop("tokens-at-flag")]
    campaign.files["new-full"].score(_FULL_CASES[0], "M4", {"violations": 1})
    campaign.clear(_FULL_CASES[0], "M4", note="a quoted heading")
    code, out = campaign.command(tmp_path, capsys)
    assert code == 0
    assert out.count("not p1_sha") == 1
    assert f"commit new-cpu4: {'c3' * 20}, not p1_sha {_P1_SHA}" in out
    assert f"metric=M4 case={_FULL_CASES[0]} seed=0 note=a quoted heading" in out
    stop = next(line for line in out.splitlines() if line.startswith("M12c new windows-legacy:"))
    assert stop.endswith("verdict=FAIL machine=contended reasons=latency")
    assert "check new E8: FAIL" in out
    row = next(line for line in out.splitlines() if line.split()[:1] == ["en/stop/prompt"])
    assert row.split()[2:] == ["1/1", "0/1", "advisory"]
    (path,) = _records(tmp_path)
    record = cast("dict[str, dict[str, dict[str, object]]]", json.loads(path.read_text("utf-8")))
    assert record["runs"]["new-cpu4"]["commit"] == "c3" * 20


@pytest.mark.parametrize("peak_mib", [4096, 4097])
def test_verdict_command_shows_the_small_machine_candidate(
    campaign: _Campaign, tmp_path: Path, capsys: pytest.CaptureFixture[str], peak_mib: int
) -> None:
    """Its primary metrics stand beside the default's, with the gap a person must accept.

    Catches a candidate offered without saying that somebody has to approve it.
    """
    campaign.add("small", "t-l")
    campaign.files["small-peak"].header["peak_rss_bytes"] = peak_mib * 1024**2
    for case in _FULL_CASES:
        campaign.files["small-full"].score(case, "M7", {"tight": 7, "points": 10})
    code, out = campaign.command(tmp_path, capsys)
    assert code == 0
    chosen = "needs the maintainer's approval" if peak_mib == 4096 else "not chosen"
    assert f"T-L small beside inc: {chosen}" in out
    assert "  en/json/multi M7: 84/120 beside 96/120" in out
    assert "  gap to inc M7: -10.0 points (regression)" in out
    assert "  gap to inc M9: n/a (advisory)" in out


def test_verdict_command_checks_catalog_values(
    campaign: _Campaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The shipped entry's own values match in every field, and one altered hash shows.

    Catches a comparison that skips a field or reads both sides from one place.
    """
    entry = model_manager.DEFAULT_MODEL
    pins = {
        name: cast("object", getattr(entry, name))
        for name in ("name", "repo_id", "filename", "revision", "sha256", "size_bytes", "n_ctx")
    }
    licences = dict.fromkeys(("licence_base", "licence_gguf"), entry.license)
    campaign.models["inc"] |= {**pins, **licences, "lfs_oid": entry.sha256}
    for name in ("inc-full", "inc-cpu4", "inc-peak", "inc-legacy"):
        header = campaign.files[name].header
        header |= {"model_sha256": entry.sha256, "model_size": entry.size_bytes}
    campaign.files["inc-peak"].header["peak_rss_bytes"] = entry.peak_rss_mb * 1024**2
    code, out = campaign.command(tmp_path / "same", capsys)
    shown = [line for line in out.splitlines() if line.startswith(f"catalog {entry.id} ")]
    assert code == 0
    assert len(shown) == len(dataclasses.fields(model_manager.ModelConfig))
    assert all(line.endswith(" =") for line in shown)

    campaign.models["inc"]["sha256"] = "e5" * 32
    code, out = campaign.command(tmp_path / "altered", capsys)
    assert code == 0
    assert f"catalog {entry.id} sha256: {'e5' * 32} != {entry.sha256}" in out


def test_verdict_command_exits_2_on_zero_models(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty manifest decides nothing; catches exit 0 on a table with no rows."""
    code, out = _Campaign().command(tmp_path, capsys)
    assert code == 2
    assert "verdict: models=0 cells=0 case_runs=0" in out
    assert "nothing to decide on" in out
    assert _records(tmp_path) == []


def test_verdict_command_absent_and_unreadable_differ(
    campaign: _Campaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file that is not there and one that cannot be read say so, by name, and write nothing.

    Catches a reader that treats a parse error as absent, and one that stops at
    the first bad file.
    """
    manifest = tmp_path / "manifest.json"
    code, out = _command(tmp_path, manifest, capsys)
    assert (code, f"missing: {manifest}" in out) == (2, True)
    _ = manifest.write_text("[1]", encoding="utf-8")
    code, out = _command(tmp_path, manifest, capsys)
    assert (code, f"unreadable: {manifest}: not a JSON object" in out) == (2, True)

    broken = tmp_path / "broken.jsonl"
    _ = broken.write_text('{"kind": "header"}\nnot json\n', encoding="utf-8")
    campaign.runs_of("new")["gpu_full"] = str(broken)
    del campaign.files["new-peak"]
    code, out = campaign.command(tmp_path, capsys)
    assert code == 2
    assert "missing: new-peak" in out
    assert f"unreadable: {broken}: Expecting value" in out
    assert f"missing: {broken}" not in out
    assert _records(tmp_path) == []


def test_verdict_command_exits_2_on_void_evidence(
    campaign: _Campaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Evidence that cannot carry its figure is refused with its reason, not decided on."""
    campaign.files["new-cpu4"].lines[0]["contended"] = True
    code, out = campaign.command(tmp_path, capsys)
    assert code == 2
    assert f"refused: --verdict {tmp_path / 'manifest.json'}: new cpu4_ref: {_SLOW}" in out
    assert "was contended" in out
    del campaign.files["new-peak"].lines[0]["document_chars"]
    code, out = campaign.command(tmp_path, capsys)
    assert code == 2
    assert "new-peak: M8 needs the case_run lines' document_chars" in out
    assert _records(tmp_path) == []


@pytest.mark.parametrize(
    "terms",
    [
        {"p1_sha": None},
        {"ships_v": "false"},
        {"required_legs": "windows-legacy"},
        {"required_legs": ["windows-legacy", 1]},
    ],
)
def test_verdict_command_refuses_malformed_terms(
    campaign: _Campaign,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    terms: dict[str, object],
) -> None:
    """A quoted ``false`` is not false; catches it read as a shipped graphics set."""
    code, out = campaign.command(tmp_path, capsys, **terms)
    assert code == 2
    assert "the manifest needs p1_sha (text), ships_v (true or false)" in out


def _judge_alike(wide: _Campaign, folder: Path, *, gating: bool = True) -> None:
    """Every compared file judged by the judges ``folder``'s calibration was made with."""
    judges = [{"sha256": _JUDGE}]
    wide.judge({"inc": 8, "new": 8})
    wide.files["new-base"].m9 = list(wide.files["new-full"].m9)
    for name in _COMPARED:
        wide.files[name].header["judged"] = {"judges": judges, "prompt_hash": "asked"}
    calibration = {
        "judges": judges,
        "judge_prompt_hash": "asked",
        "languages": {"en": {"gating": gating, "primary": _JUDGE}},
    }
    (folder / "calibration").mkdir(parents=True)
    _ = (folder / "calibration" / "calibration.json").write_text(json.dumps(calibration), "utf-8")


def _faithfulness_row(out: str) -> list[str]:
    """The corpus row the rules read; each judge's own row carries its sha256 as well."""
    rows = [line.split() for line in out.splitlines()]
    return next(row[2:] for row in rows if row[:2] == ["aggregate", "M9"] and len(row) == 5)


@pytest.mark.parametrize("gating", [True, False])
def test_verdict_command_says_whether_faithfulness_gated(
    wide: _Campaign, tmp_path: Path, capsys: pytest.CaptureFixture[str], *, gating: bool
) -> None:
    """Files judged alike gate together; when no language gates, the decision says so.

    Catches a lost gate nobody is told about, and the warning printed when M9 did gate.
    """
    _judge_alike(wide, tmp_path, gating=gating)
    code, out = wide.command(tmp_path, capsys)
    assert code == 0
    assert _faithfulness_row(out) == (
        ["96/120", "96/120", "tie"] if gating else ["0/0", "0/0", "advisory"]
    )
    assert f"M9 gates in: {'en' if gating else 'no language'}" in out.splitlines()
    after = out.splitlines()[-1]
    assert after.startswith("decision: " if gating else "M9 advisory: faithfulness did not gate")


@pytest.mark.parametrize("odd", _COMPARED)
@pytest.mark.parametrize(
    "judged",
    [
        {"judges": [{"sha256": _JUDGE}], "prompt_hash": "reworded"},
        {"judges": [{"sha256": "another"}], "prompt_hash": "asked"},
        {"judges": [{"sha256": _JUDGE}], "prompt_hash": "asked", "grammar": "held"},
        None,
    ],
    ids=["prompt", "judge", "grammar", "unjudged"],
)
def test_verdict_command_refuses_files_that_gate_differently(
    wide: _Campaign,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    odd: str,
    judged: dict[str, object] | None,
) -> None:
    """One file judged otherwise stops the verdict, and every file is named with what it gates.

    Catches a default decided without faithfulness because of one file, the first one
    included: every pair with it agrees that nothing gates.
    """
    _judge_alike(wide, tmp_path)
    del wide.files[odd].header["judged"]
    if judged is not None:
        wide.files[odd].header["judged"] = judged
    code, out = wide.command(tmp_path, capsys)
    assert code == 2
    gates = "gates no language" if judged else "not judged"
    refusal = next(line for line in out.splitlines() if line.startswith("refused: "))
    for name in _COMPARED:
        assert f"{name}: {gates if name == odd else 'gates en'}" in refusal
    assert "decision:" not in out
    assert _records(tmp_path) == []


def test_verdict_command_is_a_mode_of_its_own(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It never runs beside another mode, and needs the folder it writes to."""
    argv = ["--verdict", str(tmp_path / "manifest.json")]
    with pytest.raises(SystemExit):
        _ = run.main([*argv, "--tier", "smoke"])
    assert "--tier: not allowed with argument --verdict" in capsys.readouterr().err
    assert run.main(argv) == 2
    assert "refused: --verdict needs --eval-dir" in capsys.readouterr().out
