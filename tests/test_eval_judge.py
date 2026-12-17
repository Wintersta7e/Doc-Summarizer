# SPDX-License-Identifier: MIT
"""Tests for ``scripts/eval/judge.py``: claims, evidence, prompt and verdict parsing.

Fixtures are short project-written texts about a lighthouse keeper, a village
bakery and a river ferry.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from docsummarizer import provenance
from eval import judge, metrics

if TYPE_CHECKING:
    import pytest

_LOG = logging.getLogger(__name__)

EN_EIGHT = (
    "The lighthouse stands on a rock at the harbour mouth. "
    "Its keeper climbs the stairs every evening at dusk. "
    "He trims the wick and polishes the great lens. "
    "Ships steer by its beam through the narrow channel. "
    "In winter storms the spray reaches the lantern room. "
    "The keeper writes the weather in a log each hour. "
    "A supply boat brings oil and bread every second week. "
    "The light has not failed once in forty years."
)
# Filler with none of the claim's characters, then the one passage it draws on.
ZH_FILLER = (
    "村里的面包店每天清晨五点开门。店主先把炉子烧热再开始揉面。"
    "孩子们放学后常常来买刚出炉的面包。每个周末店门口总是排起长队。"
)
ZH_PASSAGE = "河边的渡船每天早上六点开出。船夫会先检查绳子再让乘客上船。"
ZH_DOC = ZH_FILLER * 24 + ZH_PASSAGE
# Shares the passage's two-character words, never four characters in a row.
ZH_CLAIM = "绳子和乘客由船夫检查"


def _sentences(text: str) -> list[str]:
    return [text[start:end] for start, end in provenance.split_sentences(text)]


def test_evidence_prefers_the_cited_sentence_and_neighbours() -> None:
    spans = provenance.split_sentences(EN_EIGHT)
    sentences = _sentences(EN_EIGHT)
    assert len(spans) == 8
    middle = judge.evidence_for("x", EN_EIGHT, citation=spans[4], whole=True)
    first = judge.evidence_for("x", EN_EIGHT, citation=spans[0], whole=False)
    _LOG.info("cited 4: %r; cited 0: %r", middle, first)
    assert middle.source == first.source == "citation"
    assert _sentences(middle.text) == sentences[2:7]
    assert _sentences(first.text) == sentences[0:3]


def test_evidence_windows_use_cjk_bigrams() -> None:
    """Catches 4-grams on CJK: no window shares a 4-gram, so the first three would win."""
    evidence = judge.evidence_for(ZH_CLAIM, ZH_DOC, citation=None, whole=False)
    _LOG.info(
        "document %s chars, evidence %s chars, source %s",
        len(ZH_DOC),
        len(evidence.text),
        evidence.source,
    )
    assert evidence.source == "windows"
    assert ZH_PASSAGE in evidence.text
    assert len(evidence.text) < len(ZH_DOC)
    assert ZH_DOC.index(ZH_PASSAGE) > judge.WINDOWS * judge.WINDOW_STRIDE + judge.WINDOW_CHARS


def test_evidence_windows_use_latin_fourgrams_in_document_order() -> None:
    claim = "The keeper keeps a weather log."
    evidence = judge.evidence_for(claim, EN_EIGHT * 3, citation=None, whole=False)
    _LOG.info("evidence: %r", evidence)
    assert evidence.source == "windows"
    assert "weather in a log" in evidence.text
    assert len(evidence.text) < len(EN_EIGHT * 3)


def test_off_language_claims_get_the_whole_document() -> None:
    claim = "The ferry leaves the river bank at six every morning."
    whole = judge.needs_whole(claim, "zh", cross_language=False)
    evidence = judge.evidence_for(claim, ZH_DOC, citation=None, whole=whole)
    same = judge.needs_whole(ZH_PASSAGE, "zh", cross_language=False)
    crossed = judge.needs_whole(ZH_PASSAGE, "zh", cross_language=True)
    _LOG.info("en claim whole %s, zh claim whole %s, cross-language %s", whole, same, crossed)
    assert whole
    assert evidence == judge.Evidence(ZH_DOC, "whole")
    assert not same
    assert crossed


def test_parse_verdict_reads_one_word() -> None:
    answers = {
        "SUPPORTED": "SUPPORTED",
        "unsupported.": "UNSUPPORTED",
        "**UNSUPPORTED**": "UNSUPPORTED",
        "Supported — the text says": "SUPPORTED",
        "UNSUPPORTED": "UNSUPPORTED",
        "Maybe": None,
        "<think>": None,
        "": None,
    }
    parsed = {answer: judge.parse_verdict(answer) for answer in answers}
    _LOG.info("parsed: %s", parsed)
    assert parsed == answers


def test_claims_sharing_evidence_run_consecutively() -> None:
    a, b = judge.Evidence("first passage", "windows"), judge.Evidence("second", "citation")
    claims = [judge.Claim(i, f"claim {i}", None) for i in range(5)]
    pairs = list(zip(claims, (a, b, a, b, a), strict=True))
    ordered = judge.order_claims(pairs)
    _LOG.info("order: %s", [claim.index for claim, _ in ordered])
    assert [claim.index for claim, _ in ordered] == [0, 2, 4, 1, 3]
    assert [evidence for _, evidence in ordered] == [a, a, a, b, b]


def _point(text: str, start: int | None = None) -> dict[str, object]:
    citation = (
        None if start is None else {"start": start, "end": start + 5, "quote": "q", "score": 1}
    )
    return {"text": text, "citation": citation}


def test_claims_follow_display_order() -> None:
    lead = "The keeper tends the light. Ok."
    detailed: dict[str, object] = {
        "result": {
            "lead": lead,
            "points": [_point("Ships steer by the beam.", 10), _point("Oil comes by boat.")],
            "sections": None,
            "text": "",
        }
    }
    structured: dict[str, object] = {
        "result": {
            "lead": None,
            "points": [],
            "sections": {
                "RESULTS": [_point("The light never failed.", 30)],
                "PURPOSE": [_point("Guide ships into the harbour.")],
            },
            "text": "",
        }
    }
    prose: dict[str, object] = {
        "result": {"lead": None, "points": [], "sections": None, "text": EN_EIGHT + " Ok."}
    }
    got = {
        name: judge.claims_for(run, metrics.split_units)
        for name, run in (("detailed", detailed), ("structured", structured), ("prose", prose))
    }
    for name, claims in got.items():
        _LOG.info("%s: %s", name, claims)
    assert got["detailed"] == [
        judge.Claim(0, "The keeper tends the light.", None),
        judge.Claim(1, "Ok.", None),
        judge.Claim(2, "Ships steer by the beam.", (10, 15)),
        judge.Claim(3, "Oil comes by boat.", None),
    ]
    assert [claim.text for claim in got["structured"]] == [
        "Guide ships into the harbour.",
        "The light never failed.",
    ]
    assert got["structured"][1].citation == (30, 35)
    assert [claim.text for claim in got["prose"]] == _sentences(EN_EIGHT)
    assert judge.claims_for({"result": None}, metrics.split_units) == []


def test_judge_prompt_puts_evidence_first_and_is_hashed(monkeypatch: pytest.MonkeyPatch) -> None:
    messages = judge.judge_messages("EVIDENCE TEXT", "CLAIM TEXT")
    user = messages[1]["content"]
    before = judge.judge_prompt_hash()
    monkeypatch.setattr(judge, "JUDGE_USER", judge.JUDGE_USER + " ")
    after = judge.judge_prompt_hash()
    _LOG.info("roles %s, hash %s -> %s", [m["role"] for m in messages], before, after)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == judge.JUDGE_SYSTEM
    assert user.index("EVIDENCE TEXT") < user.index("CLAIM TEXT")
    assert len(before) == 64
    assert before != after
