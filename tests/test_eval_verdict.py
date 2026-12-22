# SPDX-License-Identifier: MIT
"""Tests for ``scripts/eval/verdict.py``: the rules that choose the default model.

Every model, figure and file name here is made up; only the shipped entry's own
file name appears, to hold its catalog id.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest

from docsummarizer import model_manager
from eval import metrics, verdict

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
