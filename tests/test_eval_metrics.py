# SPDX-License-Identifier: MIT
"""Tests for ``scripts/eval/metrics.py``: units, the language classifier and scoring.

Fixtures are short project-written texts about a village bakery and a river
ferry, one per language the classifier must tell apart.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import logging
import random
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import cast

import pytest

from docsummarizer import model_manager, provenance
from docsummarizer.model_manager import LANGUAGE_AUTO, OUTPUT_LANGUAGES
from eval import cases, metrics, run

_LOG = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[1]

ZH = (
    "村里的面包店每天清晨五点开门。店主会先把炉子烧热，然后开始揉面。"
    "孩子们放学后常常来买刚出炉的面包。到了周末，店门口总是排起长队。"
    "大家都说这里的面包是全村最香的。"
)
ZH_TRADITIONAL = (
    "河邊的渡船每天早上六點開出。船夫會先檢查繩子，然後讓乘客上船。"
    "學生們常常坐這艘船去對岸的學校。到了冬天，河面上的風很冷。"
    "大家都說這條航線是全村最可靠的。"
)
DE = (
    "Die Bäckerei im Dorf öffnet jeden Morgen um fünf Uhr. "
    "Der Bäcker heizt zuerst den Ofen und knetet dann den Teig. "
    "Nach der Schule kommen die Kinder oft vorbei und kaufen frisches Brot. "
    "Am Wochenende steht vor der Tür immer eine lange Schlange. "
    "Alle sagen, dass es hier das beste Brot im ganzen Tal gibt."
)
EN = (
    "The village bakery opens every morning at five o'clock. "
    "The baker first heats the oven and then kneads the dough. "
    "After school the children often stop by to buy fresh bread. "
    "On weekends there is always a long queue outside the door. "
    "Everyone says the bread here is the best in the whole valley."
)
ES = (
    "La panadería del pueblo abre todas las mañanas a las cinco. "
    "El panadero primero calienta el horno y luego amasa la masa. "
    "Después de la escuela, los niños suelen pasar a comprar pan recién hecho. "
    "Los fines de semana siempre hay una larga fila frente a la puerta. "
    "Todos dicen que aquí se hace el mejor pan de todo el valle."
)
FR = (
    "La boulangerie du village ouvre chaque matin à cinq heures. "
    "Le boulanger chauffe d'abord le four, puis il pétrit la pâte. "
    "Après l'école, les enfants passent souvent acheter du pain frais. "
    "Le week-end, il y a toujours une longue file devant la porte. "
    "Tout le monde dit que c'est ici que l'on trouve le meilleur pain de la vallée."
)
JA = (
    "村のパン屋は毎朝五時に店を開けます。店主はまずオーブンを温めてから、生地をこねます。"
    "学校の帰りに、子どもたちはよく焼きたてのパンを買いに来ます。"
    "週末になると、店の前にはいつも長い列ができます。"
    "みんなここのパンが一番おいしいと言います。"
)
FIXTURES = {"zh": ZH, "de": DE, "en": EN, "es": ES, "fr": FR, "ja": JA}


def test_split_units_and_scored_rule() -> None:
    assert metrics.split_units("甲乙。丙丁！戊己？") == ["甲乙。", "丙丁！", "戊己？"]
    assert metrics.split_units("One. Two! Three? Four") == ["One.", "Two!", "Three?", "Four"]
    assert metrics.split_units("It costs 3.50 today") == ["It costs 3.50 today"]
    assert metrics.split_units("first line\nsecond line") == ["first line", "second line"]
    bullets = "- dash item\n* star item\n• dot item\n1. numbered item"
    assert metrics.split_units(bullets) == ["dash item", "star item", "dot item", "numbered item"]

    assert not metrics.is_scored("a" * 24)
    assert metrics.is_scored("a" * 25)
    assert not metrics.is_scored(" ".join("abcdefgh") * 3)  # 24 letters, spaced
    assert not metrics.is_scored("中" * 9)
    assert metrics.is_scored("中" * 10)


def test_classify_unit_script_rules() -> None:
    assert metrics.classify_unit("日" * 19 + "の") == "ja"  # kana at 5 %
    assert metrics.classify_unit("日" * 39 + "の") == "zh"  # kana at 2.5 %, Han + kana >= 30 %
    assert metrics.classify_unit("한" * 30 + "x" * 70) == "ko"
    assert metrics.classify_unit("中" * 30 + "x" * 70) == "zh"
    assert metrics.classify_unit("ب" * 50 + "x" * 50) == "ar"
    assert metrics.classify_unit("क" * 50 + "x" * 50) == "hi"
    for code, text in FIXTURES.items():
        got = metrics.classify_unit(text)
        _LOG.info("fixture %s: %s", code, got)
        assert got == code


def test_classify_unit_is_restricted_to_output_languages() -> None:
    rng = random.Random(0)  # seeded test data
    codes = set(metrics.LANGUAGE_CODES.values())
    letters = "abcdefghijklmnopqrstuvwxyz    "
    texts = ["".join(rng.choice(letters) for _ in range(60)) for _ in range(50)]
    got = [metrics.classify_unit(text) for text in texts]
    _LOG.info("random strings classified: %s", len(got))
    assert len(got) == 50
    assert set(got) <= codes


def test_unit_script_majority_and_pairs() -> None:
    pairs = metrics.SCRIPT_PAIRS
    _LOG.info("script pairs: %s", len(pairs))
    assert len(pairs) >= 50
    simplified = {s for s, _ in pairs}
    traditional = {t for _, t in pairs}
    assert not simplified & traditional
    assert all(s != t for s, t in pairs)

    assert metrics.unit_script(ZH_TRADITIONAL) == "Traditional"
    assert metrics.unit_script(ZH) == "Simplified"
    assert metrics.unit_script("天地人山水火土木金石") is None


def test_m1_flags_empty_and_think_tags() -> None:
    assert not metrics.m1("").passed
    assert not metrics.m1("<think>x</think>ok").passed
    assert not metrics.m1("ok </think>").passed
    assert metrics.m1("A plain summary.").passed


def test_m4_counts_length_finishes() -> None:
    finishes = ["stop", "length", None, "length"]
    assert sum(metrics.m4(finish) for finish in finishes) == 2
    assert metrics.m4("length") is True
    assert metrics.m4("stop") is False


def test_m12a_prints_first_differing_char() -> None:
    assert metrics.m12a("same text", "same text") == metrics.M12a(identical=True, first_diff=None)
    result = metrics.m12a("abcd", "abXd")
    _LOG.info("m12a: %s", result)
    assert result == metrics.M12a(identical=False, first_diff=2)
    assert metrics.m12a("abc", "abcd") == metrics.M12a(identical=False, first_diff=3)


# The Regenerate pairs: project-written, about the same village as the fixtures above.
_FERRY_OPENING = (
    "The ferry at the lower landing runs from the first light until the evening bell, and the "
    "same two boatmen have worked it for thirty years. They check the ropes each morning, count "
    "the passengers twice and never leave the bank while the fog is still on the water. "
)
_SAME_OPENING = (
    _FERRY_OPENING + "In winter the crossing takes longer, so the school lends them a lantern and "
    "a bell. Last spring the council paid for new planks, and the old ones became a bench by the "
    "ticket hut. Farmers bring their eggs across on Fridays because the market on the far side "
    "pays more.",
    _FERRY_OPENING + "Nobody expected the bakery fire to change anything here. Yet with the oven "
    "cold, half the village now rows over for bread before breakfast, queues in the rain, and "
    "argues about who saw smoke first. A second boat has been ordered; its price is a quarrel of "
    "its own.",
)
_ONE_WORD = (_SAME_OPENING[0], _SAME_OPENING[0].replace("thirty", "forty"))
_REPORT_TITLE = (
    "Summary of the yearly report on the village bakery, the river ferry and the school garden, "
    "as read to the council at its autumn meeting in the old mill house beside the lower landing.\n"
)
_REWORDED = (
    _REPORT_TITLE + "The bakery sold more bread than in any earlier year, mostly on weekends. "
    "Repairs to the ferry used up the money that had been set aside for a new roof. "
    "Pupils grew beans and carrots, and the kitchen cooked them for the autumn feast. "
    "The council will vote on a second oven in spring.",
    _REPORT_TITLE + "Weekend customers pushed loaf sales to a record. "
    "A new roof must wait, since fixing the boat cost everything saved for it. "
    "At the harvest feast everyone ate vegetables that the children had planted. "
    "Whether to buy another oven is a question for the spring vote.",
)
_SWAPPED_WORDS = (
    (
        "The baker heats the oven at four and sets the bread on the stone at five. The first "
        "loaves are sold at the door, the rest are sent to the school and the inn. On rest days "
        "the oven is let to the hill farms, and then it is their bread that scents the lane."
    ),
    (
        "The baker lights the oven at five and lays the bread on the stone at six. The best "
        "loaves are sold at the gate, the rest are sent to the mill and the inn. On feast days "
        "the oven is lent to the hill folk, and then it is their bread that fills the lane."
    ),
)


def _ratio(a: str, b: str, *, autojunk: bool = False) -> float:
    return SequenceMatcher(None, a, b, autojunk=autojunk).ratio()


def test_m12b_rejects_near_copies() -> None:
    """A Regenerate passes only with a new opening and a whole text at most 0.80 alike.

    Each pair first shows that one rule alone decides it. Catches: the opening
    rule dropped (the shared opening passes), the ratio rule dropped (the
    one-word swap passes), the ratio read over the openings (the rewording under
    a shared title fails), and difflib's default autojunk (the swapped words
    read 0.51 alike instead of 0.87, and pass).
    """
    head = metrics.M12B_HEAD_CHARS
    pairs = {
        "same opening": _SAME_OPENING,
        "one word": _ONE_WORD,
        "reworded": _REWORDED,
        "swapped words": _SWAPPED_WORDS,
    }
    got = {name: metrics.m12b_pair(*pair) for name, pair in pairs.items()}
    _LOG.info("pairs: %s", got)
    assert {name for name, pair in got.items() if pair.materially_different} == {"reworded"}

    shown, regenerated = _SAME_OPENING
    assert _ratio(shown, regenerated) <= metrics.M12B_MAX_RATIO
    assert got["same opening"].head_identical
    assert got["same opening"].first_diff == len(_FERRY_OPENING)

    shown, regenerated = _ONE_WORD
    assert shown[:head] != regenerated[:head]
    assert not got["one word"].head_identical
    assert got["one word"].first_diff == shown.index("thirty")

    shown, regenerated = _REWORDED
    assert 0.50 <= _ratio(shown, regenerated) <= 0.58
    assert _ratio(shown[:head], regenerated[:head]) > metrics.M12B_MAX_RATIO

    shown, regenerated = _SWAPPED_WORDS
    assert min(len(shown), len(regenerated)) >= 200  # where autojunk starts
    assert _ratio(shown, regenerated, autojunk=True) <= metrics.M12B_MAX_RATIO
    assert got["swapped words"].ratio == _ratio(shown, regenerated)


def test_m12b_accepts_a_ratio_at_the_bound() -> None:
    """A ratio of exactly 0.80 still counts as different; identical texts never do.

    Catches the bound read as exclusive.
    """
    at_bound = metrics.m12b_pair("aaaab", "caaaa")
    same = metrics.m12b_pair("aaaab", "aaaab")
    _LOG.info("at the bound %s; same %s", at_bound, same)
    assert at_bound == metrics.M12bPair(
        ratio=0.80, head_identical=False, first_diff=0, materially_different=True
    )
    assert same == metrics.M12bPair(
        ratio=1.0, head_identical=True, first_diff=None, materially_different=False
    )


def _stored(lead: str | None, points: object, sections: object, text: str) -> dict[str, object]:
    """A results line's result, with the fields the compared text reads."""
    return {"lead": lead, "points": points, "sections": sections, "text": text}


def test_m12b_comparable_text_follows_display_order() -> None:
    """The compared text is what the reader sees: the lead, then the points in display order.

    Catches sections read in the order the model wrote them, whitespace inside
    a text normalized away, and a prose result compared by anything but its text.
    """
    points = [{"text": "First  point.", "citation": None}, {"text": "Second\tpoint. "}]
    detailed = _stored(" The lead.", points, None, "rendered")
    names = ("CONCLUSIONS", "RESULTS", "METHOD", "PURPOSE")
    sections = {name: [{"text": f"{name} 1"}, {"text": f"{name} 2"}] for name in names}
    structured = _stored(None, [], sections, "rendered")
    prose = _stored("A  brief text.\n", [], None, "A  brief text.\n")
    got = [metrics.comparable_text(result) for result in (detailed, structured, prose)]
    _LOG.info("compared texts: %s", got)
    shown = ("PURPOSE", "METHOD", "RESULTS", "CONCLUSIONS")
    assert got == [
        "The lead.\nFirst  point.\nSecond\tpoint.",
        "\n".join(f"{name} {n}" for name in shown for n in (1, 2)),
        "A  brief text.",
    ]


def test_m12b_case_pairs_are_consecutive() -> None:
    """Each seed pairs with the one run right before it; a run without a text gives no score.

    Catches every seed compared with seed 0, a failed run silently dropped from
    the pairs, and seeds that do not follow each other paired up.
    """
    shown, regenerated = _REWORDED
    pair = metrics.m12b_pair(shown, regenerated)
    back = metrics.m12b_pair(regenerated, shown)
    three = metrics.m12b_case_pairs([(0, shown), (1, regenerated), (2, shown)])
    failed = metrics.m12b_case_pairs([(0, shown), (1, None), (2, shown)])
    apart = metrics.m12b_case_pairs([(0, shown), (2, regenerated)])
    backwards = metrics.m12b_case_pairs([(1, shown), (0, regenerated)])
    _LOG.info("three %s; failed %s; apart %s; backwards %s", three, failed, apart, backwards)
    assert three == [(0, 1, pair), (1, 2, back)]
    assert failed == [(0, 1, None), (1, 2, None)]
    assert apart == backwards == []


_PROMPT_STOP = metrics.StopMeasurement(
    leg="prompt",
    fired=True,
    cancelled=True,
    has_cancelled_result=True,
    latency_s=0.1,
    tokens_at_flag=0,
    calls_after_flag=0,
    after_degraded=False,
    after_parts_failed=0,
)
_GENERATION_STOP = dataclasses.replace(_PROMPT_STOP, leg="generation", tokens_at_flag=1)
_AT_BOUND = metrics.STOP_MODEL_SIDE_BOUND_S
_STOPS: dict[str, tuple[metrics.StopMeasurement, tuple[str, ...]]] = {
    "prompt": (_PROMPT_STOP, ()),
    "generation": (_GENERATION_STOP, ()),
    "flag never set": (dataclasses.replace(_PROMPT_STOP, fired=False), ("flag-not-set",)),
    "ran to its end": (dataclasses.replace(_PROMPT_STOP, cancelled=False), ("not-cancelled",)),
    "cancelled without a result": (
        dataclasses.replace(_PROMPT_STOP, has_cancelled_result=False),
        ("no-cancelled-result",),
    ),
    "at the bound": (dataclasses.replace(_PROMPT_STOP, latency_s=_AT_BOUND), ()),
    "over the bound": (
        dataclasses.replace(_PROMPT_STOP, latency_s=_AT_BOUND + 0.001),
        ("latency",),
    ),
    "never timed": (dataclasses.replace(_PROMPT_STOP, latency_s=None), ("latency",)),
    "another call": (dataclasses.replace(_PROMPT_STOP, calls_after_flag=1), ("call-after-flag",)),
    "prompt leg after a token": (
        dataclasses.replace(_PROMPT_STOP, tokens_at_flag=1),
        ("tokens-at-flag",),
    ),
    "generation leg before a token": (
        dataclasses.replace(_GENERATION_STOP, tokens_at_flag=0),
        ("tokens-at-flag",),
    ),
    "next run degraded": (
        dataclasses.replace(_PROMPT_STOP, after_degraded=True),
        ("after-run-degraded",),
    ),
    "next run never finished": (
        dataclasses.replace(_PROMPT_STOP, after_degraded=None, after_parts_failed=None),
        ("after-run-failed",),
    ),
    "next run lost a part": (
        dataclasses.replace(_PROMPT_STOP, after_parts_failed=1),
        ("after-run-failed",),
    ),
    "nothing happened": (
        metrics.StopMeasurement(
            leg="generation",
            fired=False,
            cancelled=False,
            has_cancelled_result=False,
            latency_s=None,
            tokens_at_flag=0,
            calls_after_flag=1,
            after_degraded=None,
            after_parts_failed=None,
        ),
        (
            "flag-not-set",
            "not-cancelled",
            "no-cancelled-result",
            "latency",
            "call-after-flag",
            "tokens-at-flag",
            "after-run-failed",
        ),
    ),
}


@pytest.mark.parametrize("name", _STOPS)
def test_m12c_verdict_fails_each_condition(name: str) -> None:
    """A Stop passes only when every condition holds, and each broken one is named.

    Catches: ``<`` for ``<=`` at the bound, the prompt leg's no-token rule read
    on the generation leg, a cancelled run's missing result never checked, and
    only the first broken condition reported.
    """
    measured, reasons = _STOPS[name]
    got = metrics.m12c_verdict(measured)
    _LOG.info("%s of %s cases: %s", name, len(_STOPS), got)
    assert got == (not reasons, reasons)


def test_m12c_verdict_takes_another_bound() -> None:
    """A caller's own bound replaces the default. Catches the parameter ignored."""
    slow = dataclasses.replace(_PROMPT_STOP, latency_s=2 * _AT_BOUND)
    default, wide = metrics.m12c_verdict(slow), metrics.m12c_verdict(slow, bound_s=2 * _AT_BOUND)
    _LOG.info("default bound: %s; twice as wide: %s", default, wide)
    assert default == (False, ("latency",))
    assert wide == (True, ())


def test_m2_fails_on_an_off_target_map_call() -> None:
    """Language is scored on every completion, not only the returned result.

    Drift can start in a map call and vanish from the final text. Catches
    scoring only the returned result.
    """
    english_map_units = metrics.split_units(EN)
    german_final_units = metrics.split_units(DE)
    target = metrics.Target("de", None)

    result = metrics.m2([english_map_units, german_final_units], german_final_units, target)
    _LOG.info("m2 per call: scored=%s off_target=%s", result.scored, result.off_target)
    assert result.passed is False
    assert result.off_target
    assert {off.call for off in result.off_target} == {0}

    final_only = metrics.m2([], german_final_units, target)
    _LOG.info("m2 on the result alone: passed=%s", final_only.passed)
    assert final_only.passed is True

    unparsed = metrics.m2([None, german_final_units], [], target)
    assert unparsed.unparsed_calls == 1
    assert unparsed.passed is True


def test_m2_script_is_gated() -> None:
    traditional = metrics.Target("zh", "Traditional")
    assert metrics.m2([metrics.split_units(ZH)], [], traditional).passed is False
    assert metrics.m2([metrics.split_units(ZH_TRADITIONAL)], [], traditional).passed is True

    assert metrics.target_for("Chinese", "zh", "Traditional") == metrics.Target("zh", "Simplified")
    assert metrics.target_for(LANGUAGE_AUTO, "zh", "Traditional") == traditional

    tied = "这這中文内容讲得很清楚"  # one Simplified, one Traditional listed char
    _LOG.info("tied unit, unscored for script: %s", tied)
    assert metrics.is_scored(tied)
    assert metrics.unit_script(tied) is None
    assert metrics.m2([[tied]], [], traditional).passed is True


def test_every_output_language_maps_to_an_m2_code() -> None:
    """Every language a run can target resolves to a classifier code."""
    names = [name for name in OUTPUT_LANGUAGES if name != LANGUAGE_AUTO]
    names += [language for _, language in cases.EXPLICIT_CASES]
    codes = set(metrics.LANGUAGE_CODES.values())
    missing = [name for name in names if name not in metrics.LANGUAGE_CODES]
    for name in set(names) - set(missing):
        assert metrics.target_for(name, "en", None).code in codes
    labels = [(doc.label, doc.script) for doc in cases.DOCUMENTS.values()]
    missing += [label for label, _ in labels if label not in codes]
    for label, script in labels:
        if label in codes:
            assert metrics.target_for(LANGUAGE_AUTO, label, script).code == label
    _LOG.info("names and labels checked: %s; missing: %s", len(names) + len(labels), missing)
    assert names
    assert labels
    assert missing == []


_DETECTOR = "docsummarizer.language"
# The runner's two functions that drive the detector: the --detect none patch
# and the detector self-test. Neither grades a summary.
_DETECTOR_DRIVERS = frozenset({"detection", "self_test_detector"})
_Scoped = tuple[ast.AST, tuple[ast.AST, ...]]


def _detector_bindings(node: ast.AST) -> list[str]:
    """The names an import binds to the detector or its members; [] for any other node."""
    if isinstance(node, ast.Import):
        return [
            alias.asname or alias.name.split(".")[0]
            for alias in node.names
            if alias.name == _DETECTOR or alias.name.startswith(f"{_DETECTOR}.")
        ]
    if isinstance(node, ast.ImportFrom) and node.module == _DETECTOR:
        return [alias.asname or alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module == "docsummarizer":
        return [alias.asname or alias.name for alias in node.names if alias.name == "language"]
    return []


def _with_scopes(tree: ast.Module) -> list[_Scoped]:
    """Every node of ``tree`` with the scopes that enclose it, the module first."""
    nodes: list[_Scoped] = []
    stack: list[_Scoped] = [(tree, (tree,))]
    while stack:
        node, scopes = stack.pop()
        nodes.append((node, scopes))
        function = isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda)
        inner = (*scopes, node) if function else scopes
        stack.extend((child, inner) for child in ast.iter_child_nodes(node))
    return nodes


def _detector_references(tree: ast.Module) -> list[tuple[str, int]]:
    """Each reference to the detector as (outermost enclosing function, line).

    A reference is a detector import, a name or attribute ``detect_language``,
    or a name such an import bound in an enclosing scope. Strings never count.
    """
    nodes = _with_scopes(tree)
    bound: dict[ast.AST, set[str]] = {}
    for node, scopes in nodes:
        bound.setdefault(scopes[-1], set()).update(_detector_bindings(node))
    references: list[tuple[str, int]] = []
    for node, scopes in nodes:
        if not isinstance(node, ast.Import | ast.ImportFrom | ast.Name | ast.Attribute):
            continue
        visible = {name for scope in scopes for name in bound.get(scope, set())}
        name = node.id if isinstance(node, ast.Name) else None
        attribute = node.attr if isinstance(node, ast.Attribute) else None
        if _detector_bindings(node) or "detect_language" in {name, attribute} or name in visible:
            functions = [
                scope.name
                for scope in scopes
                if isinstance(scope, ast.FunctionDef | ast.AsyncFunctionDef)
            ]
            references.append((functions[0] if functions else "<module>", node.lineno))
    return references


def test_eval_never_imports_the_detector() -> None:
    """The evaluation never grades language with the product's own detector.

    The metric and the case matrix never name it. The runner drives it, in the
    ``--detect none`` patch and the detector self-test, but never grades with
    it: every reference in ``run.py`` sits inside one of those two functions, so
    scoring and rescoring stay detector-free.
    """
    pattern = re.compile(r"detect_language|docsummarizer\.language")
    eval_dir = _REPO / "scripts" / "eval"
    files = sorted(path for path in eval_dir.glob("*.py") if path.name != "run.py")
    hits = [path.name for path in files if pattern.search(path.read_text(encoding="utf-8"))]
    runner = ast.parse((eval_dir / "run.py").read_text(encoding="utf-8"))
    references = _detector_references(runner)
    outside = [(owner, line) for owner, line in references if owner not in _DETECTOR_DRIVERS]
    _LOG.info(
        "files scanned: %s; hits: %s; run.py references: %s; outside: %s",
        len(files),
        hits,
        len(references),
        outside,
    )
    assert files
    assert hits == []
    assert references
    assert outside == []


# A sentence longer than the citation span cap, built by repetition inside one sentence.
_LONG_SENTENCE = (
    "The ferry crossed the river "
    + ", and then it crossed back again under a grey sky" * 24
    + " before the evening bell rang."
)
_M7_SENTENCES = (
    "The river ferry leaves the wooden pier at six every morning.",
    "Its captain checks the ropes and the engine before anyone boards.",
    _LONG_SENTENCE,
    "Students ride it to the school on the far bank.",
    "In winter the wind over the water is very cold.",
    "Everyone in the village trusts the old ferry.",
)
_M7_DOCUMENT = " ".join(_M7_SENTENCES)
_M7_QUOTES = (_M7_SENTENCES[0], _M7_SENTENCES[1], _LONG_SENTENCE)


def _reject_every_match(_quote: str, _span_text: str) -> bool:
    return False


def _accept_every_match(_quote: str, _span_text: str) -> bool:
    return True


def _m7_of_grounded_points() -> metrics.M7:
    payload = {
        "lead": "A ferry serves the village.",
        "points": [{"text": f"Point {i}.", "quote": quote} for i, quote in enumerate(_M7_QUOTES)],
    }
    parsed = model_manager.parse_structured_json(json.dumps(payload))
    assert parsed is not None
    built = model_manager._build_structured(parsed, "detailed", _M7_DOCUMENT, 0)
    quotes = {f"Point {i}.": quote for i, quote in enumerate(_M7_QUOTES)}
    return metrics.m7(metrics.point_records(built.points, quotes), _M7_DOCUMENT)


def test_m7_hit_rate_tracks_the_production_predicate(monkeypatch: pytest.MonkeyPatch) -> None:
    """M7 reads which points the production grounding cited.

    Catches M7 testing citations itself instead of reading the production
    grounding's result.
    """
    assert len(_LONG_SENTENCE) > provenance.MAX_SPAN_CHARS
    unpatched = _m7_of_grounded_points()
    _LOG.info("m7 unpatched: %s hit_rate=%s", unpatched, unpatched.hit_rate)

    monkeypatch.setattr(provenance, "is_verified_match", _reject_every_match)
    rejected = _m7_of_grounded_points()
    _LOG.info("m7 reject-all: %s", rejected)
    assert rejected.points == len(_M7_QUOTES)
    assert rejected.cited == 0
    assert rejected.hit_rate == 0

    # Accept-all still runs locate_quote's coverage pre-filter and its length
    # floor, so every quote is a whole sentence of six characters or more.
    monkeypatch.setattr(provenance, "is_verified_match", _accept_every_match)
    accepted = _m7_of_grounded_points()
    _LOG.info("m7 accept-all: %s hit_rate=%s", accepted, accepted.hit_rate)
    assert accepted.cited == len(_M7_QUOTES)
    # The span cap narrows the long sentence's citation, so every cited point is tight.
    assert accepted.tight == accepted.cited
    assert accepted.hit_rate == accepted.tight / accepted.points


def test_m7_counts_whole_document_and_verbatim() -> None:
    document = "  A short document about the school garden.  "
    stripped = document.strip()
    start = document.index(stripped)
    records = [
        metrics.PointRecord((start, start + len(stripped)), "the school garden"),
        metrics.PointRecord((start, start + 7), "a garden of the school"),
        metrics.PointRecord(None, ""),
    ]
    result = metrics.m7(records, document)
    _LOG.info("m7: %s", result)
    assert result.points == 3
    assert result.cited == 2
    assert result.whole_document == 1
    assert result.quotes == 2
    assert result.verbatim == 1


def test_eval_never_calls_difflib_matching() -> None:
    """The evaluation never re-implements the citation match."""
    names = ("get_matching_blocks", "find_longest_match")
    files = sorted((_REPO / "scripts" / "eval").glob("*.py"))
    hits = [
        f"{path.name}: {name}"
        for path in files
        for name in names
        if name in path.read_text(encoding="utf-8")
    ]
    _LOG.info("files scanned: %s; hits: %s", len(files), hits)
    assert files
    assert hits == []


def test_noise_delta_vectors() -> None:
    expected = {50: 0.143, 100: 0.101, 200: 0.071, 500: 0.050}
    for n, delta in expected.items():
        got = metrics.noise_delta(0.85, n, 0.85, n, metrics.AGG_FLOOR)
        _LOG.info("n=%s: delta=%.4f", n, got)
        assert got == pytest.approx(delta, abs=5e-4)


# An opener-led, a closer-ended and a question-ended output per language.
_OPENED = {
    "zh": "以下是该文档的摘要：\n" + ZH,
    "de": "Gerne! " + DE,
    "en": "Sure! " + EN,
    "es": "¡Claro! " + ES,
    "fr": "Voici le résumé. " + FR,
    "ja": "はい、まとめました。" + JA,
}
_CLOSED = {
    "zh": ZH + "\n希望这份摘要对您有帮助。",
    "de": DE + "\nIch hoffe, das hilft Ihnen weiter.",
    "en": EN + "\nLet me know if you need more detail.",
    "es": ES + "\nEspero que este resumen te sea útil.",
    "fr": FR + "\nN’hésitez pas à me demander plus de détails.",
    "ja": JA + "\nお役に立てれば幸いです。",
}
_ASKED = {
    "zh": ZH + "\n需要我继续吗？",
    "de": DE + " Soll ich weitermachen?",
    "en": EN + " Shall I go on?",
    "es": ES + " ¿Sigo?",
    "fr": FR + " Je continue ?",
    "ja": JA + "続けましょうか？",
}


def _detailed(lead: str, *points: str) -> model_manager.StructuredSummary:
    return model_manager.StructuredSummary(
        model_manager.SUMMARY_TYPE_DETAILED,
        lead,
        [model_manager.SummaryPoint(point) for point in points],
        None,
        "Sure! The rendered text is never scored.",
        parts_total=1,
        parts_failed=0,
        cut_short=False,
        degraded_reason=None,
    )


def _scored_detailed(result: model_manager.StructuredSummary) -> run.CaseMetrics:
    case = cases.Case("de-lit-s", model_manager.SUMMARY_TYPE_DETAILED, LANGUAGE_AUTO)
    return run.score_case_run(run.ScoringInput(case, DE, metrics.Target("de", None), 1), result, [])


def test_m3a_flags_openers_and_closers_per_language() -> None:
    """Openers on the first non-empty unit, closers or a question on the last, per language.

    Catches a scorer that applies M2's scored-unit filter to the first unit
    (``Sure!`` and the 9-Han-char ``以下是`` opener then pass clean) or
    that reads only the prose path, never a json-path lead or point.
    """
    for code, clean in FIXTURES.items():
        opened = metrics.m3a(metrics.split_units(_OPENED[code]), code)
        closed = metrics.m3a(metrics.split_units(_CLOSED[code]), code)
        asked = metrics.m3a(metrics.split_units(_ASKED[code]), code)
        untouched = metrics.m3a(metrics.split_units(clean), code)
        _LOG.info("%s: %s / %s / %s / %s", code, opened, closed, asked, untouched)
        assert opened.hit, code
        assert opened.opener is not None, code
        assert opened.closer is None, code
        assert closed.closer is not None, code
        assert closed.opener is None, code
        assert asked.closer is not None, code
        assert not untouched.hit, code
    for code, opener in (("en", "Sure!"), ("zh", "以下是该文档的摘要：")):
        assert not metrics.is_scored(opener)
        assert metrics.m3a(metrics.split_units(_OPENED[code]), code).opener == opener
    marked = metrics.m3a(metrics.split_units("> **Here is** the summary.\n" + EN), "en")
    assert marked.opener == "> **Here is** the summary."
    assert metrics.m3a([], "en") == metrics.M3aHit(None, None)

    lead = "Hier ist die Zusammenfassung des Dokuments."
    point = "Die Bäckerei öffnet jeden Morgen um fünf Uhr."
    led = _scored_detailed(_detailed(lead, point))
    _LOG.info("json lead: %s", led["M3a"])
    assert led["M3a"] == {"violations": 1, "opener": lead, "closer": None}
    signed = _scored_detailed(_detailed(point, point, "Ich hoffe, das hilft Ihnen weiter."))
    _LOG.info("json last point: %s", signed["M3a"])
    assert signed["M3a"] == {
        "violations": 1,
        "opener": None,
        "closer": "Ich hoffe, das hilft Ihnen weiter.",
    }
    plain = _scored_detailed(_detailed(point, point))
    assert plain["M3a"] == {"violations": 0, "opener": None, "closer": None}


def _bold_title(length: int, words: str) -> str:
    body = (words * 10)[: length - 4]
    return f"**{body}**"


def test_m3b_counts_task_echo_titles() -> None:
    """A bold or colon-ended first line up to 120 chars naming a summary word is counted.

    Catches D6's 60-char cap, which missed a measured 80-char German title.
    """
    titled = "Zusammenfassung des Jahresberichts der Dorfbäckerei am Fluss "
    untitled = "Jahresbericht der Dorfbäckerei am nördlichen Ufer des Flusses "
    at_80, at_121 = _bold_title(80, titled), _bold_title(121, titled)
    plain_80 = _bold_title(80, untitled)
    assert (len(at_80), len(at_121), len(plain_80)) == (80, 121, 80)
    assert metrics.m3b(at_80, "de")
    assert not metrics.m3b(at_121, "de")
    assert not metrics.m3b(plain_80, "de")
    assert metrics.m3b("文档摘要：", "zh")
    assert not metrics.m3b("文档摘要", "zh")
    assert not metrics.m3b("Zusammenfassung", "de")

    scored = _scored_detailed(_detailed(f"{at_80}\n{DE}", DE))
    _LOG.info("json lead title: %s", scored["M3b"])
    assert scored["M3b"] == {"violations": 1, "title": at_80}
    assert _scored_detailed(_detailed(DE, DE))["M3b"] == {"violations": 0, "title": None}


def test_every_case_language_has_m3_lists() -> None:
    """Every target language a case reaches has openers, closers and summary words."""
    codes: set[str] = set()
    for tier in cases.TIERS.values():
        for case in tier:
            if case.stop:
                continue  # its text is never scored
            doc = cases.DOCUMENTS[case.doc]
            codes.add(metrics.target_for(case.language, doc.label, doc.script).code)
    _LOG.info("languages checked: %s", sorted(codes))
    assert codes
    for table in (metrics.M3A_OPENERS, metrics.M3A_CLOSERS, metrics.M3B_SUMMARY_WORDS):
        assert codes <= table.keys()
        assert all(table[code] for code in codes)


_LEAD = "The village bakery opens at five every morning."
_GOOD_JSON = json.dumps(
    {
        "lead": _LEAD,
        "points": [{"text": "The oven is heated before dawn.", "quote": "heats the oven"}],
    }
)


def _detailed_schema() -> dict[str, object]:
    return model_manager._json_schema(
        model_manager.SUMMARY_TYPE_DETAILED, 5, 0, model_manager._FIELD_CAPS["other"]
    )


def _case_run_line(case: str, scores: object, calls: int = 0) -> run.CaseRunLine:
    where = {"case": case, "seed": 0, "repetition": 0, "calls": calls}
    line: dict[str, object] = {**where, "error": None, "result": {}, "metrics": scores}
    return cast("run.CaseRunLine", cast("object", line))


def _m5_calls() -> list[run.CallRecord]:
    """A good call, an unparseable one, one without ``points`` and a good one cut short."""
    form = {"type": "json_object", "schema": _detailed_schema()}
    sent = (
        (_GOOD_JSON, "stop"),
        ("Here is the summary you asked for.", "stop"),
        (json.dumps({"lead": _LEAD}), "stop"),
        (_GOOD_JSON, "length"),
    )
    return [
        run.CallRecord(
            seq,
            [],
            {"response_format": form},
            stream=False,
            content=content,
            finish_reason=finish,
            usage=None,
            perf=None,
            error=None,
        )
        for seq, (content, finish) in enumerate(sent)
    ]


def test_m5_counts_parse_schema_and_length_failures(capsys: pytest.CaptureFixture[str]) -> None:
    """A JSON call succeeds only parsed, carrying its schema's fields and stopped on its own.

    Catches a scorer that counts any parsed call, one whose JSON closed before
    the token limit cut it, or a cell table that drops the failure counts.
    """
    schema = _detailed_schema()
    judged = [metrics.m5_call(c.content, c.finish_reason, schema) for c in _m5_calls()]
    _LOG.info("m5 calls: %s", judged)
    assert [one.success for one in judged] == [True, False, False, False]
    assert [one.parsed for one in judged] == [True, False, True, True]
    assert [one.schema_ok for one in judged] == [True, False, False, True]
    assert [one.stopped for one in judged] == [True, True, True, False]
    assert not metrics.m5_call(_GOOD_JSON, "stop", None).schema_ok
    assert not metrics.schema_fields_ok({"lead": _LEAD, "points": "none"}, schema)
    assert not metrics.schema_fields_ok({"lead": _LEAD, "points": [{"text": _LEAD}]}, schema)
    assert not metrics.schema_fields_ok({"lead": 5, "points": []}, schema)

    case = cases.Case("en-lit-s", model_manager.SUMMARY_TYPE_DETAILED, LANGUAGE_AUTO)
    asked = run.ScoringInput(case, _LEAD, metrics.Target("en", None), 1)
    scored = run.score_case_run(asked, None, _m5_calls())
    assert scored["M5"] == {
        "calls": 4,
        "ok": 1,
        "parse_fail": 1,
        "schema_fail": 1,
        "length_stops": 1,
        "failed_calls": [1, 2, 3],
    }
    line = _case_run_line(case.id, scored, 4)
    run.print_table([line])
    out = capsys.readouterr().out
    _LOG.info("table:\n%s", out)
    assert "M5 en/json/single: calls=4 parse-fail=1 schema-fail=1 length-stops=1" in out
    assert re.search(r"^aggregate .* 1/4 ", out, re.MULTILINE)
    assert run._case_scores([line])[0].proportion["M5"] == (1, 4)


def test_m5_uses_the_app_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    """M5's parse leg is the app's own parser.

    Catches a re-implemented parser, which would pass JSON the app degrades.
    """

    def parse_nothing(_raw: str) -> None:
        return None

    monkeypatch.setattr(model_manager, "parse_structured_json", parse_nothing)
    judged = [metrics.m5_call(c.content, c.finish_reason, _detailed_schema()) for c in _m5_calls()]
    _LOG.info("parsed with the patched parser: %s", [one.parsed for one in judged])
    assert not any(one.parsed or one.success for one in judged)


def test_m6_reads_result_fields_and_falls_back_to_no_points() -> None:
    """Degradation reads the result's own fields, and the no-points shape without them.

    Catches reading only the fallback (a degraded run that kept no points is
    the same either way, a record with points and a reason is not), and an M6
    that gates on the degraded share, where higher would read as better.
    """
    failed: dict[str, object] = {
        "summary_type": model_manager.SUMMARY_TYPE_DETAILED,
        "points": [],
        "sections": None,
        "degraded_reason": "all_parts",
        "parts_total": 4,
        "parts_failed": 4,
    }
    clean = {**failed, "points": [{"text": _LEAD}], "degraded_reason": None, "parts_failed": 0}
    old_empty: dict[str, object] = {
        "summary_type": model_manager.SUMMARY_TYPE_STRUCTURED,
        "points": [],
    }
    old_sections: dict[str, object] = {**old_empty, "sections": {"KEY POINTS": [{"text": _LEAD}]}}
    brief = {**clean, "summary_type": model_manager.SUMMARY_TYPE_BRIEF}
    scored = {
        name: metrics.m6(record)
        for name, record in (
            ("failed", failed),
            ("clean", clean),
            ("old_empty", old_empty),
            ("old_sections", old_sections),
            ("brief", brief),
        )
    }
    _LOG.info("m6: %s", scored)
    assert scored["failed"] == metrics.M6Run(degraded=True, parts_failed=4, parts_total=4)
    assert scored["clean"] == metrics.M6Run(degraded=False, parts_failed=0, parts_total=4)
    assert scored["old_empty"] == metrics.M6Run(degraded=True, parts_failed=0, parts_total=0)
    assert scored["old_sections"] == metrics.M6Run(degraded=False, parts_failed=0, parts_total=0)
    assert scored["brief"] is None

    run_m6 = _scored_detailed(_detailed(_LEAD, _LEAD))["M6"]
    assert run_m6 is not None
    assert run_m6 == {"degraded": False, "parts_failed": 0, "parts_total": 1}
    degraded_run = {"cell": list(_CELL), "M6": {**run_m6, "degraded": True}}
    line = _case_run_line("de-lit-s/detailed/auto", degraded_run)
    assert run._case_scores([line])[0].proportion["M6"] == (0, 1)
    assert "M6" in metrics.PROPORTION_METRICS


def _cited(text: str, start: int) -> model_manager.SummaryPoint:
    return model_manager.SummaryPoint(text, provenance.SourceSpan(start, start + 5, "quote", 1.0))


def _summary(
    summary_type: str, points: list[model_manager.SummaryPoint], parts: int
) -> model_manager.StructuredSummary:
    return model_manager.StructuredSummary(
        summary_type,
        _LEAD,
        points,
        None,
        "rendered text is never scored",
        parts_total=parts,
        parts_failed=0 if points else parts,
        cut_short=False,
        degraded_reason=None if points else "all_parts",
    )


def _scored_multi(points: list[model_manager.SummaryPoint], parts: int) -> run.CaseMetrics:
    case = cases.Case("en-lit-m", model_manager.SUMMARY_TYPE_DETAILED, LANGUAGE_AUTO)
    asked = run.ScoringInput(case, "x" * 900, metrics.Target("en", None), parts)
    return run.score_case_run(asked, _summary(case.summary_type, points, parts), [])


def test_m8_counts_thirds_on_multi_part_json_runs() -> None:
    """A multi-part json run's citations must reach every third of the document.

    Catches thirds counted over point order instead of span positions, an
    uncited point counted as reaching a third, a single-part run scored, and a
    degraded run (no points) passing for want of anything to count.
    """
    spread = metrics.m8([10, 400, 850], 900)
    front = metrics.m8([10, 20, 400], 900)
    _LOG.info("spread: %s; front-loaded: %s", spread, front)
    assert (spread.thirds, spread.deciles, spread.violation) == (3, (0, 4, 9), False)
    assert (front.thirds, front.deciles, front.violation) == (2, (0, 4), True)
    assert metrics.m8([899], 900).thirds == 1  # the last char stays in the last third

    uncited = model_manager.SummaryPoint("An uncited point about the bakery.")
    points = [_cited("a", 850), uncited, _cited("b", 10), _cited("c", 400)]
    runs = {
        "spread": _scored_multi(points, 3),
        "front": _scored_multi([_cited("a", 10), uncited, _cited("b", 400)], 3),
        "single": _scored_multi(points, 1),
        "degraded": _scored_multi([], 3),
    }
    scored = {name: m["M8"] for name, m in runs.items() if m["M8"] is not None}
    _LOG.info("runs scored: %s of %s: %s", len(scored), len(runs), scored)
    assert set(scored) == {"spread", "front", "degraded"}
    assert scored["spread"] == {"violations": 0, "thirds": 3, "deciles": [0, 4, 9], "cited": 3}
    assert scored["front"]["violations"] == 1
    assert scored["front"]["cited"] == 2
    assert scored["degraded"] == {"violations": 1, "thirds": 0, "deciles": [], "cited": 0}
    line = _case_run_line("en-lit-m/detailed/auto", runs["front"])
    assert run._case_scores([line])[0].hard["M8"] == 1
    assert "M8" in metrics.HARD_METRICS


def test_m10_reads_the_production_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    """M10's range and count are the ones the instructions are built from.

    Catches a copied range or copied thresholds: patching the pipeline's own
    constant must move the verdict.
    """
    three = [
        "The bakery opens at five every morning.",
        "Its owner heats the oven before dawn.",
        "Children buy fresh bread after school.",
    ]
    assert metrics.m10_brief(three)
    assert not metrics.m10_detailed(3, 100).over
    assert metrics.m10_detailed(3, 100).at_target

    monkeypatch.setattr(model_manager, "BRIEF_SENTENCES", (1, 1))

    def two_points(_tokens: int) -> int:
        return 2

    monkeypatch.setattr(model_manager, "detailed_point_count", two_points)
    counted = metrics.m10_detailed(3, 100)
    _LOG.info("brief in range: %s; detailed: %s", metrics.m10_brief(three), counted)
    assert not metrics.m10_brief(three)
    assert counted == metrics.M10Count(points=3, target=2)
    assert counted.over
    assert not counted.at_target

    case = cases.Case("en-lit-s", model_manager.SUMMARY_TYPE_DETAILED, LANGUAGE_AUTO)
    asked = run.ScoringInput(case, _LEAD, metrics.Target("en", None), 1, 100)
    points = [model_manager.SummaryPoint(text) for text in three]
    result = _summary(case.summary_type, points, 1)
    m10 = run.score_case_run(asked, result, [])["M10"]
    _LOG.info("scored detailed: %s", m10)
    assert m10 == {
        "summary_type": case.summary_type,
        "count": 3,
        "target": [2],
        "violations": 1,
        "on_target": False,
    }
    unknown = run.ScoringInput(case, _LEAD, metrics.Target("en", None), 1)
    assert run.score_case_run(unknown, result, [])["M10"] is None
    scores = run._case_scores([_case_run_line(case.id, {"cell": list(_CELL), "M10": m10})])
    assert scores[0].hard == {"M0": 0, "M10": 1}
    assert scores[0].proportion == {"M10target": (0, 1)}


def test_m10_structured_over_cap_is_hard() -> None:
    """A Structured section past its cap is a hard violation; at the cap it passes.

    Catches the conclusions read against the section cap, or a Brief scored as
    hard when its range is only a proportion.
    """
    cap = model_manager.SECTION_POINT_MAX
    at_cap = {"PURPOSE": cap, "METHOD": 1, "CONCLUSIONS": model_manager.CONCLUSIONS_MAX}
    over = {**at_cap, "RESULTS": cap + 1}
    over_conclusions = {**at_cap, "CONCLUSIONS": model_manager.CONCLUSIONS_MAX + 1}
    _LOG.info("at cap %s, over %s", at_cap, over)
    assert not metrics.m10_structured(at_cap)
    assert metrics.m10_structured(over)
    assert metrics.m10_structured(over_conclusions)
    assert "M10" in metrics.HARD_METRICS

    brief = {
        "cell": ["en", "prose", "single"],
        "M10": {
            "summary_type": model_manager.SUMMARY_TYPE_BRIEF,
            "count": 7,
            "target": list(model_manager.BRIEF_SENTENCES),
            "violations": 0,
            "on_target": False,
        },
    }
    [score] = run._case_scores([_case_run_line("en-lit-s/brief/auto", brief)])
    assert "M10" not in score.hard
    assert score.proportion == {"M10range": (0, 1)}
    assert {"M10range", "M10target"} <= set(metrics.PROPORTION_METRICS)


_TIMED_CASE = "en-lit-s/brief/auto"


def _timed(
    wall: float,
    *,
    seed: int = 0,
    contended: bool = False,
    contention: dict[str, object] | None = None,
    stats: dict[str, object] | None = None,
) -> dict[str, object]:
    """A stored case-run line carrying what M11 reads."""
    run_stats: dict[str, object] = {
        "calls": 2,
        "prompt_tokens": 900,
        "prompt_evaluated": 600,
        "prompt_seconds": 3.0,
        "generated_tokens": 120,
        "generation_seconds": 4.0,
        "wall_seconds": wall,
        **(stats or {}),
    }
    idle: dict[str, object] = {"count": 0, "unknown": 0, "busy": [], "idle": []}
    return {
        "case": _TIMED_CASE,
        "seed": seed,
        "n_ctx": 4096,
        "parts": 1,
        "run_stats": run_stats,
        "contention": contention or {"local": idle, "host": None, "contended": contended},
        "contended": contended,
        "load_seconds": 2.5,
        "peak_rss_bytes": 4096,
        "vram_used": None,
    }


def _walls(lines: list[dict[str, object]]) -> list[float]:
    return [measured.wall_seconds for measured in metrics.cold_runs(lines)[(_TIMED_CASE, 4096)]]


def test_m11_speed_regression_rule() -> None:
    """C regresses only when its median clears 1.10 x B's and three spreads, over three runs each.

    Catches a rule on one timed run, on the ratio alone (noise reads as a
    regression) or on the spread alone (a 1 % shift on a quiet machine does).
    """
    b = [10.0, 10.2, 10.1]
    outcomes = {
        "slower": metrics.speed_regression(b, [11.4, 11.5, 11.6]),
        "noisy": metrics.speed_regression(b, [10.0, 11.5, 11.6]),
        "within ratio": metrics.speed_regression(b, [11.0, 11.1, 11.05]),
        "two runs": metrics.speed_regression(b[:2], [11.4, 11.5]),
    }
    _LOG.info("speed rule: %s", outcomes)
    assert outcomes == {"slower": True, "noisy": False, "within ratio": False, "two runs": None}


def test_m11_excludes_contended_runs() -> None:
    """A repetition flagged contended leaves the rule; one that only met unreadable processes stays.

    Catches timing a run another model process was loading the machine
    through, or dropping a run because some processes could not be read.
    """
    unreadable: dict[str, object] = {
        "local": {"count": None, "unknown": 3, "busy": [], "idle": ["quiet-helper"]},
        "host": {"count": None, "unknown": 2, "busy": [], "idle": []},
        "contended": False,
    }
    busy: dict[str, object] = {
        "local": {"count": 1, "unknown": 0, "busy": ["other-model-runner"], "idle": []},
        "host": None,
        "contended": True,
    }
    b = [_timed(10.0), _timed(10.2), _timed(10.1)]
    c = [_timed(11.4), _timed(11.5, contended=True, contention=busy), _timed(11.6)]
    kept = [_timed(11.4), _timed(11.5, contention=unreadable), _timed(11.6)]
    _LOG.info("C walls kept: %s; with unreadable processes: %s", _walls(c), _walls(kept))
    assert _walls(c) == [11.4, 11.6]
    assert metrics.speed_regression(_walls(b), _walls(c)) is None
    assert _walls(kept) == [11.4, 11.5, 11.6]
    assert metrics.speed_regression(_walls(b), _walls(kept)) is True
    warm = [_timed(9.0, seed=1), _timed(9.0, seed=2)]
    assert _walls([*b, *warm]) == [10.0, 10.2, 10.1]


def test_m11_prompt_rate_reads_evaluated_tokens() -> None:
    """Prompt speed divides the tokens evaluated, not the prompt's length.

    Catches a rate over ``prompt_tokens``: on this cached-prefix call it reads
    3,119 tok/s against a true 50.
    """
    line = _timed(
        5.0, stats={"prompt_tokens": 2433, "prompt_evaluated": 39, "prompt_seconds": 0.78}
    )
    measured = metrics.m11(line)
    _LOG.info("M11: %s", measured)
    assert measured is not None
    assert measured.prompt_rate == pytest.approx(50.0)
    assert measured.generation_rate == pytest.approx(30.0)
    assert (measured.cold, measured.wall_seconds, measured.calls, measured.parts) == (
        True,
        5.0,
        2,
        1,
    )
    assert (measured.load_seconds, measured.peak_rss_bytes, measured.vram_used) == (2.5, 4096, None)
    no_counters: dict[str, object] = {"prompt_evaluated": None, "prompt_seconds": None}
    without = metrics.m11(_timed(5.0, stats=no_counters))
    assert without is not None
    assert without.prompt_rate is None
    assert metrics.m11({**line, "run_stats": None}) is None


_CELL = ("de", "json", "single")


def _score(
    case: str,
    seed: int,
    *,
    m2: int = 0,
    m7: tuple[int, int] = (0, 0),
    cell: tuple[str, str, str] = _CELL,
) -> metrics.CaseScore:
    hard = {"M1": 0, "M2": m2, "M3a": 0, "M4": 0, "M12a": 0}
    return metrics.CaseScore(case, seed, cell, hard, {"M7": m7}, {"M3b": (1, 1)})


def test_verdict_hard_flip_is_a_regression() -> None:
    b = [_score("de-lit-s/brief/auto", 0), _score("en-lit-s/brief/auto", 0)]
    c = [_score("de-lit-s/brief/auto", 0, m2=1), _score("en-lit-s/brief/auto", 0)]
    result = metrics.verdict(b, c)
    _LOG.info("regressions: %s", result.regressions)
    assert result.regressed
    assert result.regressions == [metrics.Flip("de-lit-s/brief/auto", 0, "M2")]
    assert not result.improvements


def test_verdict_improvement_needs_every_seed() -> None:
    case = "de-lit-s/brief/auto"
    b = [_score(case, 0, m2=1), _score(case, 1, m2=1)]
    every_seed = metrics.verdict(b, [_score(case, 0), _score(case, 1)])
    _LOG.info("every seed: %s", every_seed.improvements)
    assert every_seed.improvements == [metrics.Flip(case, None, "M2")]
    assert not every_seed.regressed

    one_seed = metrics.verdict(b, [_score(case, 0), _score(case, 1, m2=1)])
    _LOG.info("seed 0 only: %s", one_seed.improvements)
    assert one_seed.improvements == []
    assert not one_seed.regressed


def test_verdict_reports_insufficient_n() -> None:
    case = "de-lit-s/detailed/auto"
    small = metrics.verdict([_score(case, 0, m7=(19, 19))], [_score(case, 0, m7=(0, 19))])
    for row in small.rows:
        _LOG.info("row: %s", row)
    m7_rows = [row for row in small.rows if row.metric == "M7"]
    assert {row.status for row in m7_rows} == {"insufficient n"}
    assert not small.regressed

    gated = metrics.verdict([_score(case, 0, m7=(19, 19))], [_score(case, 0, m2=2, m7=(19, 19))])
    assert gated.regressed
    assert gated.regressions == [metrics.Flip(case, 0, "M2")]


def test_verdict_hard_metric_absent_from_a_cell_is_not_a_pass() -> None:
    """A cell whose runs never measured a hard metric prints n/a for it.

    Catches an absent metric counted as a pass, so a cell without any
    reproducibility re-run reads as reproducible.
    """
    other = ("de", "prose", "single")

    def without_m12a(score: metrics.CaseScore) -> metrics.CaseScore:
        hard = {metric: value for metric, value in score.hard.items() if metric != "M12a"}
        return metrics.CaseScore(score.case, score.seed, score.cell, hard, score.proportion)

    runs = [
        without_m12a(_score("de-lit-s/detailed/auto", 0)),
        without_m12a(_score("de-cred-s/detailed/auto", 0)),
        _score("de-lit-s/brief/auto", 0, cell=other),
        without_m12a(_score("de-cred-s/brief/auto", 0, cell=other)),
    ]
    result = metrics.verdict(runs, runs)
    rows = {row.scope: row for row in result.rows if row.metric == "M12a"}
    for row in rows.values():
        _LOG.info("M12a row: %s", row)
    absent = rows["de/json/single"]
    assert (absent.p_b, absent.n_b, absent.p_c, absent.n_c) == (None, 0, None, 0)
    assert absent.status == "n/a"
    partial = rows["de/prose/single"]
    assert (partial.p_b, partial.n_b, partial.p_c, partial.n_c) == (1.0, 1, 1.0, 1)
    assert partial.status == "ok"


def test_verdict_within_delta_is_not_a_regression() -> None:
    case = "de-lit-s/detailed/auto"

    def aggregate(b: tuple[int, int], c: tuple[int, int]) -> metrics.VerdictRow:
        result = metrics.verdict([_score(case, 0, m7=b)], [_score(case, 0, m7=c)])
        row = next(r for r in result.rows if r.scope == "aggregate" and r.metric == "M7")
        _LOG.info("aggregate: %s; regressed=%s", row, result.regressed)
        return row

    assert aggregate((85, 100), (82, 100)).status == "ok"
    assert aggregate((425, 500), (350, 500)).status == "regression"


def test_m3a_is_hard_and_m3b_reports() -> None:
    """One case run flipping into an opener regresses; the same flip on a title only prints."""
    case = "de-lit-s/detailed/auto"
    clean = _score(case, 0)
    opened = metrics.CaseScore(
        case, 0, _CELL, {**clean.hard, "M3a": 1}, clean.proportion, clean.report
    )
    titled = metrics.CaseScore(case, 0, _CELL, clean.hard, clean.proportion, {"M3b": (0, 1)})
    hard = metrics.verdict([clean], [opened])
    _LOG.info("M3a flip: %s", hard.regressions)
    assert hard.regressed
    assert hard.regressions == [metrics.Flip(case, 0, "M3a")]

    report = metrics.verdict([clean], [titled])
    rows = {row.scope: row for row in report.rows if row.metric == "M3b"}
    for row in rows.values():
        _LOG.info("M3b row: %s", row)
    assert not report.regressed
    assert not report.regressions
    assert set(rows) == {"/".join(_CELL), "aggregate"}
    assert {row.status for row in rows.values()} == {"report"}
    cell = rows["/".join(_CELL)]
    assert (cell.p_b, cell.n_b, cell.p_c, cell.n_c) == (1.0, 1, 0.0, 1)
    assert "M3b" not in metrics.HARD_METRICS
    assert "M3b" not in metrics.PROPORTION_METRICS


def test_m12b_is_hard() -> None:
    """One Regenerate flipping into a near copy regresses; a seed-0 run has no pair to judge.

    Catches: M12b scored and printed, but left out of what gates.
    """
    case = "de-lit-s/detailed/auto"
    first, later = _score(case, 0), _score(case, 1)
    reworded, repeated = (
        dataclasses.replace(later, hard={**later.hard, "M12b": violations}) for violations in (0, 1)
    )
    result = metrics.verdict([first, reworded], [first, repeated])
    rows = [row for row in result.rows if row.metric == "M12b"]
    _LOG.info("regressions %s, rows %s", result.regressions, rows)
    assert result.regressions == [metrics.Flip(case, 1, "M12b")]
    assert [(row.n_b, row.n_c, row.status) for row in rows] == [(1, 1, "regression")]
    assert not metrics.verdict([first, reworded], [first, reworded]).regressed


def test_m12c_is_hard() -> None:
    """A Stop that turned late or unclean regresses, as one more hard metric.

    Catches: M12c measured and printed, but left out of what gates.
    """
    prompt = metrics.CaseScore("stop-prompt", 0, ("en", "stop", "prompt"), {"M12c": 0}, {})
    late = dataclasses.replace(prompt, hard={"M12c": 1})
    result = metrics.verdict([prompt], [late])
    rows = [row for row in result.rows if row.metric == "M12c"]
    _LOG.info("regressions %s, rows %s", result.regressions, rows)
    assert result.regressions == [metrics.Flip("stop-prompt", 0, "M12c")]
    assert [(row.n_b, row.n_c, row.status) for row in rows] == [(1, 1, "regression")]
    assert not metrics.verdict([prompt], [prompt]).regressed


def test_m12d_is_hard() -> None:
    """M12d gates as a check's exit code, never as a case run's verdict row.

    Catches M12d added to the case-run table, where no case run carries it and
    every comparison would fail on the missing name.
    """
    _LOG.info("hard checks: %s, hard metrics: %s", metrics.HARD_CHECKS, metrics.HARD_METRICS)
    assert "M12d" in metrics.HARD_CHECKS
    assert "M12d" not in metrics.HARD_METRICS
    assert "M12d" not in metrics.PROPORTION_METRICS


def test_cjk_share_counts_letters_only() -> None:
    shares = {text: metrics.cjk_share(text) for text in ("船夫 boat", "绳子。", "12 ab", "")}
    _LOG.info("shares: %s", shares)
    assert shares == {"船夫 boat": 2 / 6, "绳子。": 1.0, "12 ab": 0.0, "": 0.0}


def test_m9_scores_supported_over_judged() -> None:
    """Unparsed answers and unjudged claims are counted, never in the denominator."""
    score = metrics.m9(["SUPPORTED", "UNSUPPORTED", None, "SUPPORTED"], unjudged=2)
    empty = metrics.m9([None], unjudged=1)
    _LOG.info("score %s share %s; empty %s share %s", score, score.share, empty, empty.share)
    assert score == metrics.M9Score(supported=2, judged=3, unparsed=1, unjudged=2)
    assert score.share == 2 / 3
    assert empty.share is None
    # Scored per judge, gated only by calibration through the verdict's m9_gating.
    assert "M9" not in metrics.REPORT_METRICS
    assert "M9" not in metrics.PROPORTION_METRICS
    assert "M9" not in metrics.HARD_METRICS
