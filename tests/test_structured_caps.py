# SPDX-License-Identifier: MIT
"""Every string a JSON answer writes is bounded in its schema.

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
    LEVELS_DOCUMENT_SENTENCES,
    LEVELS_POINT_TOKENS,
    STRUCTURED_CT_REPLY,
    STRUCTURED_REPLY,
    ScriptLLM,
    answer,
    consolidate,
    document,
    long_document,
    long_points,
    make_summarizer,
    steps,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pytest

    from tests.pipeline_fakes import Call

# (point text, quote, conclusion text) caps, in characters, by script.
LATIN = (650, 700, 1000)
CJK = (200, 200, 500)
# (lead, point text, quote) caps of a Detailed answer.
DETAILED_LATIN = (450, 400, 1000)
DETAILED_CJK = (350, 250, 300)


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


def _detailed_caps(schema: Mapping[str, object]) -> tuple[object, object, object]:
    """(lead, point text, quote) ``maxLength`` of a Detailed single-pass or map schema."""
    fields = _props(schema)
    item = _props(fields["points"]["items"])
    lead, text, quote = (
        field.get("maxLength") for field in (fields["lead"], item["text"], item["quote"])
    )
    return lead, text, quote


def _strings(node: object) -> list[dict[str, object]]:
    """Every string node of a JSON schema, at any depth."""
    if isinstance(node, list):
        return [found for item in cast("list[object]", node) for found in _strings(item)]
    if not isinstance(node, dict):
        return []
    entry = cast("dict[str, object]", node)
    own = [entry] if entry.get("type") == "string" else []
    return own + [found for value in entry.values() for found in _strings(value)]


def _cjk_document(sentences: int) -> str:
    return "".join(
        f"第{i}条记录河北岸的磨坊今天磨了{i}袋大麦工人们把面粉运到了镇上。"
        for i in range(sentences)
    )


def _undetected(_text: str) -> None:
    return None


def _summarize(
    text: str,
    language: str = "auto",
    n_ctx: int = 16384,
    summary_type: str = SUMMARY_TYPE_STRUCTURED,
) -> ScriptLLM:
    reply = STRUCTURED_REPLY if summary_type == SUMMARY_TYPE_STRUCTURED else DETAILED_REPLY
    llm = ScriptLLM(answer(reply))
    _ = make_summarizer(llm, n_ctx).summarize_structured(text, summary_type, language=language)
    return llm


def _json_schemas(llm: ScriptLLM) -> list[dict[str, object]]:
    """The schema of every JSON call ``llm`` received."""
    return [_schema(call) for call in llm.calls if "response_format" in call.kwargs]


def test_no_step_sends_a_string_without_a_cap() -> None:
    """Every string of every JSON step's schema is capped, whatever the type, script or language.

    Walks the schemas the steps send rather than naming their fields, so a
    string added later cannot arrive open. Mutation caught: any one cap left
    out of any one step.
    """
    seen: set[tuple[str, str]] = set()
    for summary_type, map_reply, ct_reply in (
        (SUMMARY_TYPE_DETAILED, DETAILED_REPLY, DETAILED_CT_REPLY),
        (SUMMARY_TYPE_STRUCTURED, STRUCTURED_REPLY, STRUCTURED_CT_REPLY),
    ):
        levels = consolidate(long_points(summary_type, LEVELS_POINT_TOKENS), ct_reply)
        plain = consolidate(map_reply, ct_reply)
        for text, respond in (
            (document(6), plain),
            (_cjk_document(8), plain),
            (_cjk_document(400), plain),
            (document(LEVELS_DOCUMENT_SENTENCES), levels),
        ):
            for language in ("auto", "English", "Chinese"):
                llm = ScriptLLM(respond)
                result = make_summarizer(llm, 4096).summarize_structured(
                    text, summary_type, language=language
                )
                found = steps(llm.calls, summary_type, result.parts_total)
                for call, step in zip(llm.calls, found, strict=True):
                    seen.add((step, summary_type))
                    strings = _strings(_schema(call))
                    assert strings, (step, summary_type)
                    for node in strings:
                        cap = node.get("maxLength")
                        assert isinstance(cap, int), (step, summary_type, language)
                        assert 0 < cap <= GRAMMAR_MAX_STRING, (step, summary_type, cap)
    types = (SUMMARY_TYPE_DETAILED, SUMMARY_TYPE_STRUCTURED)
    assert seen == {(step, kind) for step in ("J1", "JM", "CG", "CT") for kind in types}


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


def test_every_structured_map_part_is_capped() -> None:
    """Each JM part of a Structured run carries the caps."""
    llm = _summarize(long_document(), n_ctx=4096)
    # A map answer holds only sections; a consolidation's also its conclusions.
    maps = [call for call in llm.calls if set(_props(_schema(call))) == {"sections"}]
    assert len(maps) > 1
    assert all(_caps(_schema(call)) == LATIN for call in maps)


def test_detailed_strings_are_capped_by_script_in_the_single_pass_and_every_map_part() -> None:
    """A Detailed quote's cap follows the document's script; the lead's and texts' the output's.

    Mutation caught: a Detailed string without ``maxLength``, a map part left
    open, Structured's caps used for Detailed, or one field's caps swapped
    between the scripts.
    """

    def found(text: str, language: str = "auto") -> set[tuple[object, object, object]]:
        schemas = _json_schemas(_summarize(text, language, 4096, SUMMARY_TYPE_DETAILED))
        return {_detailed_caps(schema) for schema in schemas if "points" in _props(schema)}

    for latin, cjk in (
        (document(6), _cjk_document(8)),
        (long_document(), _cjk_document(400)),
    ):
        assert found(latin) == {DETAILED_LATIN}
        assert found(cjk) == {DETAILED_CJK}
        assert found(latin, "Chinese") == {(*DETAILED_CJK[:2], DETAILED_LATIN[2])}
        assert found(cjk, "English") == {(*DETAILED_LATIN[:2], DETAILED_CJK[2])}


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
    found = {
        cast("dict[str, object]", _props(schema)["conclusions"]["items"]).get("maxLength")
        for schema in _json_schemas(llm)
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


def test_detailed_consolidation_leads_are_capped_by_script() -> None:
    """A Detailed consolidation writes only its lead, under the lead's cap at every level.

    It follows the named language's script, or with none that of the points it
    is written from. Mutation caught: an open lead, or one under another
    field's cap.
    """
    cjk_points = [{"text": "磨坊磨了大麦。", "quote": _cjk_document(1)}] * 3
    cjk_reply = json.dumps({"lead": "磨坊很忙。", "points": cjk_points})

    def leads(text: str, map_reply: str, language: str = "auto") -> list[object]:
        llm = ScriptLLM(consolidate(map_reply, DETAILED_CT_REPLY))
        _ = make_summarizer(llm, 4096).summarize_structured(
            text, SUMMARY_TYPE_DETAILED, language=language
        )
        chosen = [_props(schema) for schema in _json_schemas(llm)]
        return [fields["lead"].get("maxLength") for fields in chosen if "select" in fields]

    latin, cjk = long_document(), _cjk_document(400)
    assert set(leads(latin, DETAILED_REPLY)) == {DETAILED_LATIN[0]}
    assert set(leads(cjk, cjk_reply)) == {DETAILED_CJK[0]}
    assert set(leads(latin, DETAILED_REPLY, "Chinese")) == {DETAILED_CJK[0]}
    assert set(leads(cjk, cjk_reply, "English")) == {DETAILED_LATIN[0]}
    levels = document(LEVELS_DOCUMENT_SENTENCES)
    grouped = leads(levels, long_points(SUMMARY_TYPE_DETAILED, LEVELS_POINT_TOKENS))
    assert len(grouped) > 1
    assert set(grouped) == {DETAILED_LATIN[0]}


# One sentence longer than a citation span, and one CJK sentence past its quote cap.
_ENDLESS_SENTENCE = (
    "The ledger of the river mill records "
    + ", ".join(f"day {i} when the north bank crew ground {i} sacks of barley" for i in range(30))
    + "."
)
_LONG_CJK_SENTENCE = (
    "账本记录" + "、".join(f"第{i}天北岸的工人磨了{i}袋大麦" for i in range(30)) + "。"
)


def test_a_capped_detailed_answer_shows_its_text_and_its_quote_still_links() -> None:
    """Detailed strings ended at their caps parse, show as written, and still cite.

    Mutation caught: a capped text altered on its way to the result, or a quote
    cut at its cap that no longer finds its sentence, in either script. A
    sentence longer than a citation span is cited by the stretch quoted.
    """
    for sentence, around, (lead_cap, text_cap, quote_cap), said in (
        (_ENDLESS_SENTENCE, document(4), DETAILED_LATIN, "The mill grinds. "),
        (_LONG_CJK_SENTENCE, _cjk_document(8), DETAILED_CJK, "磨坊磨了大麦。"),
    ):
        assert len(sentence) > quote_cap
        written = {"lead": (said * 100)[:lead_cap].strip(), "text": (said * 100)[:text_cap].strip()}
        point = {"text": written["text"], "quote": sentence[:quote_cap]}
        reply = json.dumps({"lead": written["lead"], "points": [point]})
        text = f"{around} {sentence} {around}"
        result = make_summarizer(ScriptLLM(answer(reply)), 16384).summarize_structured(
            text, SUMMARY_TYPE_DETAILED
        )
        assert result.degraded_reason is None
        assert result.lead == written["lead"]
        assert [shown.text for shown in result.points] == [written["text"]]
        citation = result.points[0].citation
        assert citation is not None
        assert citation.start == text.index(sentence)
        assert sentence.startswith(citation.quote)
        assert len(citation.quote) >= quote_cap - 1
