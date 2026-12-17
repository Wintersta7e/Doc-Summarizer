# SPDX-License-Identifier: MIT
"""Every string a Structured answer writes is bounded in its schema.

A model looping inside one field otherwise runs it to the step's output budget,
and the cut answer no longer parses. The grammar ends a field at its
``maxLength``; the fake model here does the same.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

from docsummarizer import language as language_module
from docsummarizer.model_manager import (
    _FIELD_CAPS,
    GRAMMAR_MAX_STRING,
    SUMMARY_TYPE_DETAILED,
    SUMMARY_TYPE_STRUCTURED,
)
from docsummarizer.provenance import locate_quote
from tests.pipeline_fakes import (
    DETAILED_CT_REPLY,
    DETAILED_REPLY,
    STRUCTURED_CT_REPLY,
    STRUCTURED_REPLY,
    ScriptLLM,
    answer,
    consolidate,
    document,
    long_document,
    make_summarizer,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pytest

    from tests.pipeline_fakes import Call

# (point text, quote, conclusion text) caps, in characters, by script.
LATIN = (650, 700, 1000)
CJK = (200, 200, 500)


def test_no_cap_exceeds_what_the_grammar_parser_takes() -> None:
    """A cap above the parser's ceiling crashes the real model's process, not a test.

    Mutation caught: a cap raised past ``GRAMMAR_MAX_STRING``, or the ceiling
    raised past the 1,000 measured on llama-cpp-python 0.3.35.
    """
    assert GRAMMAR_MAX_STRING == 1000
    for script, caps in _FIELD_CAPS.items():
        assert max(caps) <= GRAMMAR_MAX_STRING, (script, caps)
        assert min(caps) > 0, (script, caps)


def _schema_of(kwargs: Mapping[str, object]) -> dict[str, object]:
    return cast("dict[str, object]", cast("dict[str, object]", kwargs["response_format"])["schema"])


def _schema(call: Call) -> dict[str, object]:
    return _schema_of(call.kwargs)


def _props(node: object) -> dict[str, dict[str, object]]:
    return cast("dict[str, dict[str, object]]", cast("dict[str, object]", node)["properties"])


def _caps(schema: Mapping[str, object]) -> tuple[object, object, object]:
    """(point text, quote, conclusion text) ``maxLength`` of a Structured schema."""
    sections = _props(_props(schema)["sections"])
    caps: set[tuple[object, object]] = set()
    for name in ("PURPOSE", "METHOD", "RESULTS"):
        item = _props(sections[name]["items"])
        caps.add((item["text"].get("maxLength"), item["quote"].get("maxLength")))
    assert len(caps) == 1, caps
    ((text, quote),) = caps
    conclusion = _props(sections["CONCLUSIONS"]["items"])["text"].get("maxLength")
    return text, quote, conclusion


def _cjk_document(sentences: int) -> str:
    return "".join(
        f"第{i}条记录河北岸的磨坊今天磨了{i}袋大麦工人们把面粉运到了镇上。"
        for i in range(sentences)
    )


def _undetected(_text: str) -> None:
    return None


def _summarize(text: str, language: str = "auto", n_ctx: int = 16384) -> ScriptLLM:
    llm = ScriptLLM(answer(STRUCTURED_REPLY))
    _ = make_summarizer(llm, n_ctx).summarize_structured(
        text, SUMMARY_TYPE_STRUCTURED, language=language
    )
    return llm


def test_structured_schema_caps_every_string_by_script() -> None:
    """Quotes follow the document's script; point and conclusion text the output's.

    Mutation caught: a schema without ``maxLength``, a cap from the wrong
    script, or a quote cap read from the output language.
    """
    latin, cjk = document(6), _cjk_document(8)
    assert _caps(_schema(_summarize(latin).calls[0])) == LATIN
    assert _caps(_schema(_summarize(cjk).calls[0])) == CJK
    # A chosen output language moves the text caps, never the quote's.
    to_cjk = _caps(_schema(_summarize(latin, "Chinese").calls[0]))
    assert to_cjk == (CJK[0], LATIN[1], CJK[2])
    to_latin = _caps(_schema(_summarize(cjk, "English").calls[0]))
    assert to_latin == (LATIN[0], CJK[1], LATIN[2])
    assert _caps(_schema(_summarize(latin, "japanese").calls[0]))[0] == CJK[0]


def test_undetected_language_takes_the_document_script(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no language named, the output follows the document: so do its text caps."""
    monkeypatch.setattr(language_module, "detect_language", _undetected)
    assert _caps(_schema(_summarize(_cjk_document(8)).calls[0])) == CJK
    assert _caps(_schema(_summarize(document(6)).calls[0])) == LATIN


def test_every_map_part_is_capped_and_detailed_is_not() -> None:
    """Each JM part carries the caps; a Detailed schema stays unbounded."""
    llm = _summarize(long_document(), n_ctx=4096)
    # A map answer holds only sections; a consolidation's also its conclusions.
    maps = [call for call in llm.calls if set(_props(_schema(call))) == {"sections"}]
    assert len(maps) > 1
    assert all(_caps(_schema(call)) == LATIN for call in maps)
    detailed = ScriptLLM(answer(DETAILED_REPLY))
    _ = make_summarizer(detailed, 16384).summarize_structured(document(6), SUMMARY_TYPE_DETAILED)
    assert "maxLength" not in json.dumps(_schema(detailed.calls[0]))


# One sentence longer than the quote cap, shorter than a citation span.
_LONG_SENTENCE = (
    "The ledger of the river mill records "
    + ", ".join(f"day {i} when the north bank crew ground {i} sacks of barley" for i in range(14))
    + "."
)


def _honouring(
    index: int, messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]
) -> str:
    """Runaway fields, each ended at its ``maxLength`` the way the grammar ends it."""
    del index, messages
    if "response_format" not in kwargs:
        return "Prose summary."
    text_cap, quote_cap, conclusion_cap = (cast("int", cap) for cap in _caps(_schema_of(kwargs)))
    point = {"text": ("The mill grinds. " * 100)[:text_cap], "quote": _LONG_SENTENCE[:quote_cap]}
    sections = {name: [point] for name in ("PURPOSE", "METHOD", "RESULTS")}
    conclusion = {"text": ("The mill is busy. " * 400)[:conclusion_cap]}
    return json.dumps({"sections": {**sections, "CONCLUSIONS": [conclusion]}})


def test_a_capped_answer_parses_and_its_quote_prefix_still_links() -> None:
    """A field ended at its cap mid-sentence still parses, and a capped quote still cites.

    Mutation caught: a cap the fake grammar cannot honour, or citation needing
    the whole sentence.
    """
    assert len(_LONG_SENTENCE) > LATIN[1]
    text = f"{document(4)} {_LONG_SENTENCE} {document(2)}"
    llm = ScriptLLM(_honouring)
    result = make_summarizer(llm, 16384).summarize_structured(text, SUMMARY_TYPE_STRUCTURED)
    assert result.degraded_reason is None
    assert result.sections is not None
    purpose = result.sections["PURPOSE"][0]
    assert len(purpose.text) <= LATIN[0]
    assert purpose.citation is not None
    assert purpose.citation.quote == _LONG_SENTENCE
    assert len(result.sections["CONCLUSIONS"][0].text) <= LATIN[2]
    # The prefix alone, outside the pipeline.
    span = locate_quote(_LONG_SENTENCE[: LATIN[1]], text)
    assert span is not None
    assert text[span.start : span.end] == _LONG_SENTENCE


# A map answer written in CJK, quoting the CJK document's first sentence.
_CJK_REPLY = json.dumps(
    {
        "sections": {
            "PURPOSE": [{"text": "它记录磨坊的工作。", "quote": _cjk_document(1)}],
            "METHOD": [{"text": "它每天清点麻袋。", "quote": _cjk_document(1)}],
            "RESULTS": [{"text": "磨坊磨了大麦。", "quote": _cjk_document(1)}],
            "CONCLUSIONS": [{"text": "磨坊很忙。"}],
        }
    }
)


def _consolidation_caps(text: str, map_reply: str, language: str = "auto") -> set[object]:
    """The conclusion ``maxLength`` of every consolidation call of one Structured run."""
    llm = ScriptLLM(consolidate(map_reply, STRUCTURED_CT_REPLY))
    _ = make_summarizer(llm, 4096).summarize_structured(
        text, SUMMARY_TYPE_STRUCTURED, language=language
    )
    schemas = [_schema(call) for call in llm.calls if "response_format" in call.kwargs]
    found = {
        cast("dict[str, object]", _props(schema)["conclusions"]["items"]).get("maxLength")
        for schema in schemas
        if "conclusions" in _props(schema)
    }
    assert found, "no consolidation ran"
    return found


def test_consolidation_conclusions_are_capped_by_script(monkeypatch: pytest.MonkeyPatch) -> None:
    """A consolidation writes its conclusions itself: they carry the conclusion cap too.

    They follow the named language's script, or with none the script of the
    points they are written from. Mutation caught: an uncapped conclusion
    string, a cap from the wrong script, or, when no language is named, a
    script read from the document or from the pool's Latin section labels
    instead of the points' own text.
    """
    latin, cjk = long_document(), _cjk_document(400)
    assert _consolidation_caps(latin, STRUCTURED_REPLY) == {LATIN[2]}
    assert _consolidation_caps(cjk, _CJK_REPLY) == {CJK[2]}
    assert _consolidation_caps(latin, STRUCTURED_REPLY, "Chinese") == {CJK[2]}
    assert _consolidation_caps(cjk, _CJK_REPLY, "English") == {LATIN[2]}
    monkeypatch.setattr(language_module, "detect_language", _undetected)
    assert _consolidation_caps(cjk, _CJK_REPLY) == {CJK[2]}
    # An undetected CJK document answered in another script: the points decide.
    assert _consolidation_caps(cjk, STRUCTURED_REPLY) == {LATIN[2]}


def test_a_detailed_consolidation_lead_stays_unbounded() -> None:
    """Only Structured strings are capped; a Detailed consolidation's lead is not."""
    llm = ScriptLLM(consolidate(DETAILED_REPLY, DETAILED_CT_REPLY))
    _ = make_summarizer(llm, 4096).summarize_structured(long_document(), SUMMARY_TYPE_DETAILED)
    schemas = [_schema(call) for call in llm.calls if "response_format" in call.kwargs]
    leads = [schema for schema in schemas if "select" in _props(schema)]
    assert leads, "no consolidation ran"
    assert all("maxLength" not in json.dumps(schema) for schema in leads)
