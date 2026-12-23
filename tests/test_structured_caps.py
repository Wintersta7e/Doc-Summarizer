# SPDX-License-Identifier: MIT
"""Every string a JSON answer writes is bounded in its schema.

A model looping inside one field otherwise runs it to the step's output budget,
and the cut answer no longer parses. The grammar ends a field at its
``maxLength``; the fake model here does the same. A field that ended there is a
loop, which is as unusable as before, or a text cut in its last sentence.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, cast

import pytest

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
    QUOTE,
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

    from docsummarizer.model_manager import StructuredSummary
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


@pytest.mark.parametrize(
    ("language", "caps"),
    [
        *((name, CJK) for name in ("Simplified Chinese", "Mandarin", "Cantonese", "中文")),
        *((name, CJK) for name in ("日本語", "한국어", "zh", "zh-TW", "ja_JP", "Korean (formal)")),
        *((name, LATIN) for name in ("English", "Swahili", "Kosovan", "English (英语)")),
    ],
)
def test_a_typed_language_name_gets_its_script_caps(
    language: str, caps: tuple[int, int, int]
) -> None:
    """``-l`` takes any name, so a CJK language typed another way is still one.

    Mutation caught: only the picker's own four names known, or a code found
    inside a longer word.
    """
    text_cap, _, conclusion_cap = _caps(_schema(_summarize(document(6), language).calls[0]))
    assert (text_cap, conclusion_cap) == (caps[0], caps[2])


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


def _numbered(length: int) -> str:
    """``length`` characters of sentences that never repeat, cut wherever that falls."""
    words = (f"sack{i}{' full.' if i % 9 == 8 else ''}" for i in range(length))
    return " ".join(words)[:length]


def _numbered_cjk(length: int) -> str:
    """``length`` CJK characters that never repeat, in sentences of 20."""
    return "".join(chr(0x4E00 + i) + ("。" if i % 20 == 19 else "") for i in range(length))[:length]


def _whole(text: str, stop: str = ".") -> str:
    """``text`` up to its last ``stop``."""
    return text[: text.rindex(stop) + 1]


def _honouring(
    index: int, messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]
) -> str:
    """Long fields, each ended at its ``maxLength`` the way the grammar ends it."""
    del index, messages
    if "response_format" not in kwargs:
        return "Prose summary."
    text_cap, quote_cap, conclusion_cap = (cast("int", cap) for cap in _caps(_schema_of(kwargs)))
    point = {"text": _numbered(text_cap), "quote": _LONG_SENTENCE[:quote_cap]}
    sections = {name: [point] for name in ("PURPOSE", "METHOD", "RESULTS")}
    conclusion = {"text": _numbered(conclusion_cap)}
    return json.dumps({"sections": {**sections, "CONCLUSIONS": [conclusion]}})


def test_a_capped_answer_parses_and_its_quote_prefix_still_links() -> None:
    """A field ended at its cap keeps its whole sentences, and a capped quote still cites.

    Mutation caught: a cap the fake grammar cannot honour, a text shown broken
    off, or citation needing the whole sentence.
    """
    assert len(_LONG_SENTENCE) > LATIN[1]
    text = f"{document(4)} {_LONG_SENTENCE} {document(2)}"
    llm = ScriptLLM(_honouring)
    result = make_summarizer(llm, 16384).summarize_structured(text, SUMMARY_TYPE_STRUCTURED)
    assert result.degraded_reason is None
    assert result.sections is not None
    purpose = result.sections["PURPOSE"][0]
    assert purpose.text == _whole(_numbered(LATIN[0]))
    assert purpose.citation is not None
    assert purpose.citation.quote == _LONG_SENTENCE
    assert result.sections["CONCLUSIONS"][0].text == _whole(_numbered(LATIN[2]))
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
    """Detailed strings ended at their caps parse, show their whole sentences, and still cite.

    Mutation caught: a capped text shown broken off, or a quote cut at its cap
    that no longer finds its sentence, in either script. A sentence longer than
    a citation span is cited by the stretch quoted.
    """
    for sentence, around, (lead_cap, text_cap, quote_cap), said, stop in (
        (_ENDLESS_SENTENCE, document(4), DETAILED_LATIN, _numbered, "."),
        (_LONG_CJK_SENTENCE, _cjk_document(8), DETAILED_CJK, _numbered_cjk, "。"),
    ):
        assert len(sentence) > quote_cap
        written = {"lead": said(lead_cap), "text": said(text_cap)}
        point = {"text": written["text"], "quote": sentence[:quote_cap]}
        reply = json.dumps({"lead": written["lead"], "points": [point]})
        text = f"{around} {sentence} {around}"
        result = make_summarizer(ScriptLLM(answer(reply)), 16384).summarize_structured(
            text, SUMMARY_TYPE_DETAILED
        )
        assert result.degraded_reason is None
        assert result.lead == _whole(written["lead"], stop)
        assert [shown.text for shown in result.points] == [_whole(written["text"], stop)]
        citation = result.points[0].citation
        assert citation is not None
        assert citation.start == text.index(sentence)
        assert sentence.startswith(citation.quote)
        assert len(citation.quote) >= quote_cap - 1


_LOOP = "The mill is the mill of the mill. " * 60
_LOOP_CJK = "磨坊里的工人把大麦磨成面粉然后装袋。" * 60


def _conclusion(text: str, summary_type: str = SUMMARY_TYPE_STRUCTURED) -> str:
    """The single-pass answer whose conclusion, or Detailed lead, is ``text``."""
    if summary_type == SUMMARY_TYPE_DETAILED:
        return json.dumps({**json.loads(DETAILED_REPLY), "lead": text})
    reply = cast("dict[str, dict[str, object]]", json.loads(STRUCTURED_REPLY))
    reply["sections"]["CONCLUSIONS"] = [{"text": text}]
    return json.dumps(reply)


def _point_text(text: str, summary_type: str) -> str:
    """The single-pass answer whose first point says ``text``."""
    point = {"text": text, "quote": QUOTE}
    if summary_type == SUMMARY_TYPE_DETAILED:
        return json.dumps({"lead": "The mill grinds barley.", "points": [point]})
    reply = cast("dict[str, dict[str, object]]", json.loads(STRUCTURED_REPLY))
    reply["sections"]["PURPOSE"] = [point]
    return json.dumps(reply)


def _run(text: str, reply: str, summary_type: str) -> StructuredSummary:
    return make_summarizer(ScriptLLM(answer(reply)), 16384).summarize_structured(text, summary_type)


def test_a_field_looping_until_its_cap_falls_back_as_an_unparsed_answer_does(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The user gets the prose fallback and its note, never a sentence said thirty times.

    Mutation caught: a loop accepted because the grammar closed its string, one
    field or type left unchecked, or the looping text written to the log.
    """
    caplog.set_level(logging.DEBUG, logger="DocSummarizer")
    detailed, structured = SUMMARY_TYPE_DETAILED, SUMMARY_TYPE_STRUCTURED
    latin, cjk = document(6), _cjk_document(8)
    for text, reply, summary_type in (
        (latin, _conclusion(_LOOP[: LATIN[2]]), structured),
        (latin, _point_text(_LOOP[: LATIN[0]], structured), structured),
        (latin, _conclusion(_LOOP[: DETAILED_LATIN[0]], detailed), detailed),
        (latin, _point_text(_LOOP[: DETAILED_LATIN[1]], detailed), detailed),
        (cjk, _conclusion(_LOOP_CJK[: CJK[2]]), structured),
        (cjk, _point_text(_LOOP_CJK[: CJK[0]], structured), structured),
    ):
        caplog.clear()
        result = _run(text, reply, summary_type)
        assert (result.degraded_reason, result.text) == ("parse", "Prose summary 1.")
        said = "part 1/1: structured output unusable (loop); falling back to prose"
        assert said in caplog.messages
        assert _LOOP[:40] not in caplog.text
        assert _LOOP_CJK[:18] not in caplog.text


def test_a_loop_in_one_part_or_in_the_consolidation_costs_only_that_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A looping map part is one failed part; a looping consolidation is the plain pick.

    Mutation caught: the check on the single pass alone.
    """
    caplog.set_level(logging.INFO, logger="DocSummarizer")
    looping_map = _conclusion(_LOOP[: LATIN[2]])

    def one_part(
        index: int, messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]
    ) -> str:
        reply = looping_map if index == 0 else STRUCTURED_REPLY
        return consolidate(reply, STRUCTURED_CT_REPLY)(index, messages, kwargs)

    result = make_summarizer(ScriptLLM(one_part), 4096).summarize_structured(
        long_document(), SUMMARY_TYPE_STRUCTURED
    )
    assert (result.parts_failed, result.degraded) == (1, False)

    for summary_type, map_reply, ct_reply, shown in (
        (
            SUMMARY_TYPE_STRUCTURED,
            STRUCTURED_REPLY,
            {**json.loads(STRUCTURED_CT_REPLY), "conclusions": [_LOOP[: LATIN[2]]]},
            "The mill is busy.",
        ),
        (
            SUMMARY_TYPE_DETAILED,
            DETAILED_REPLY,
            {**json.loads(DETAILED_CT_REPLY), "lead": _LOOP[: DETAILED_LATIN[0]]},
            "The mill grinds barley.",
        ),
    ):
        caplog.clear()
        llm = ScriptLLM(consolidate(map_reply, json.dumps(ct_reply)))
        result = make_summarizer(llm, 4096).summarize_structured(long_document(), summary_type)
        assert "consolidation unusable (loop); consolidation=deterministic" in caplog.messages
        assert result.parts_failed == 0
        assert shown in result.text
        assert _LOOP[:40] not in result.text


def _ending(tail: str, length: int) -> str:
    """``length`` characters of distinct prose that end in a word and ``tail``."""
    tail = f" sold{tail}"
    return _numbered(length)[: length - len(tail)] + tail


def _shown_conclusion(text: str, document_text: str) -> str:
    result = _run(document_text, _conclusion(text), SUMMARY_TYPE_STRUCTURED)
    assert result.sections is not None, result.degraded_reason
    return result.sections["CONCLUSIONS"][0].text


@pytest.mark.parametrize(
    ("tail", "dropped"),
    [
        (". It then went on to say th", " It then went on to say th"),
        (". The mill of Dr. No", " The mill of Dr. No"),
        (". It was run by J. R. Mil", " It was run by J. R. Mil"),
        (". The yield rose to 3.", " The yield rose to 3."),
        (". The yield rose to 3.5 per ce", " The yield rose to 3.5 per ce"),
        (". 2. The mill was", " 2. The mill was"),
        (". The mill closed.", ""),
        ('." The mill cl', " The mill cl"),
    ],
)
def test_a_conclusion_cut_at_its_cap_ends_at_its_last_whole_sentence(
    tail: str, dropped: str
) -> None:
    """Mutation caught: an abbreviation, a decimal or a list's number taken for a sentence end."""
    text = _ending(tail, LATIN[2])
    assert _shown_conclusion(text, document(6)) == text.removesuffix(dropped)


_SAID = "Das Gericht wies die Klage ab."


@pytest.mark.parametrize(
    ("kept", "cut"),
    [
        (_SAID, "Es stützte sich auf Art. 5 Abs. 2 der Verordn"),
        (_SAID, "Es stützte sich auf Art. 5 Abs."),
        (_SAID, "Es nannte Rz. 5 der Beg"),
        (_SAID, "Betroffen sind Mieter bzw. Eigentümer, z. B. Bauern usw. in Berl"),
        (_SAID, "Das gilt d. h. für die Gesellschaft (Pächter usw.) im Rah"),
        ("Le tribunal retient une faute.", "Elle est réparée au sens de l'art. 1240 du co"),
        ("Le tribunal retient une faute.", "Il cite l'art. L. 121 et le chap. IV du co"),
        ("El tribunal estima la demanda.", "Cita casos, p. ej. el núm. 4 y la pág. 7 del inf"),
        ("Il giudice accoglie la domanda.", "Cita leggi, decreti, ecc. e l'art. 7 del cod"),
        ("Суд удовлетворил иск.", "Он сослался на ст. 15 и п. 3 закона, и т. д. в пол"),
        ("Суд удовлетворил иск.", "Он сослался на решение 1998 \u0433. и на пр"),
        ("The court allowed the claim.", "It relied on sec. 5 of the a"),
        # A real end that looks like an abbreviation costs its own sentence, never one more.
        ("The mill was hot. 3 men ran.", "4 men sat. 5 men st"),
        ("a) It was hot. b) It was dry.", "c) It was wet. d) It wa"),
        ("The mill closed at 9 p.m.", "The ma"),
        ("Es kamen Müller, Bauern usw.", "Die Mühle schloss früh, als si"),
    ],
)
def test_an_abbreviation_is_no_place_to_end_a_cut_text(kept: str, cut: str) -> None:
    """Catches a conclusion that stops at "Art. 5 Abs.", without the rest of what was written.

    Mutation caught: only English abbreviations known, or a list of sentences
    that begin with numbers taken for abbreviations all the way up.
    """
    text = _ending(f". {kept} {cut}", LATIN[2])
    assert _shown_conclusion(text, document(6)) == text.removesuffix(f" {cut}")


def test_a_cut_text_with_no_sure_end_stays_as_it_is() -> None:
    """Mutation caught: the last abbreviation taken after all when no sentence ends in the text."""
    text = _ending(" nach Art. 5 Abs. 2 der Verordn", LATIN[2]).replace("full.", "full,")
    assert _shown_conclusion(text, document(6)) == text


def _clauses(head: str, tails: str, length: int) -> str:
    """``length`` characters of sentences that share ``head`` and differ after it."""
    return " ".join(f"{head} {tail}." for tail in tails.split(", "))[:length]


@pytest.mark.parametrize("length", [DETAILED_LATIN[0], LATIN[0]])
@pytest.mark.parametrize(
    ("head", "tails"),
    [
        (
            "The tenant shall not, without the prior written consent of the landlord,",
            (
                "sublet the flat, keep animals, alter the walls, run a business, change the locks, "
                "store fuel, install aerials, remove fixtures, park vehicles, hang signs"
            ),
        ),
        (
            "Der Mieter darf ohne vorherige schriftliche Zustimmung des Vermieters",
            (
                "nicht untervermieten, keine Tiere halten, kein Gewerbe betreiben, keine Wände "
                "versetzen, keinen Brennstoff lagern, keine Schilder aufhängen, keine Antennen "
                "anbringen, keine Schlösser tauschen"
            ),
        ),
    ],
)
def test_clauses_with_a_common_beginning_are_no_loop(head: str, tails: str, length: int) -> None:
    """Catches a contract's list of duties losing the whole answer when it ends at its cap.

    Mutation caught: a text called a loop for its short repeats alone.
    """
    text = _clauses(head, tails, length)
    assert len(text) == length
    if length == DETAILED_LATIN[0]:
        result = _run(document(6), _conclusion(text, SUMMARY_TYPE_DETAILED), SUMMARY_TYPE_DETAILED)
        shown: str | None = result.lead
    else:
        result = _run(
            document(6), _point_text(text, SUMMARY_TYPE_STRUCTURED), SUMMARY_TYPE_STRUCTURED
        )
        assert result.sections is not None, result.degraded_reason
        shown = result.sections["PURPOSE"][0].text
    assert result.degraded_reason is None
    assert shown == _whole(text)


def test_a_long_passage_written_twice_is_a_loop() -> None:
    """Catches the rarer loop: not a phrase over and over, but one passage begun again.

    Mutation caught: a second sign that asks for more than a quarter of the text.
    """
    passage = _numbered_cjk(143)
    text = _numbered_cjk(1000)[600:707] + passage + _numbered_cjk(1000)[800:907] + passage
    assert len(text) == CJK[2]
    result = _run(_cjk_document(8), _conclusion(text), SUMMARY_TYPE_STRUCTURED)
    assert result.degraded_reason == "parse"


@pytest.mark.parametrize("stop", ["。", "\uff01", "\uff1f", "。」", ". "])
def test_cjk_sentence_ends_count(stop: str) -> None:
    """Chinese and Japanese stops need no space after them; Korean uses a Latin one with a space.

    Mutation caught: only Latin sentence ends known.
    """
    head = _numbered_cjk(420).replace("。", "、") + stop
    text = (head + "".join(chr(0x6000 + i) for i in range(CJK[2])))[: CJK[2]]
    assert _shown_conclusion(text, _cjk_document(8)) == head.strip()


def test_a_cut_conclusion_keeps_more_than_half_or_stays_as_it_is() -> None:
    """Mutation caught: a long last sentence costing most of a text, or an uncapped one trimmed."""
    early = f"The mill closed. {_numbered(LATIN[2]).replace('.', ',')}"[: LATIN[2]]
    assert _shown_conclusion(early, document(6)) == early
    unended = _numbered(LATIN[2] - 1)
    assert _shown_conclusion(unended, document(6)) == unended


def test_a_quote_cut_at_its_cap_is_found_by_its_longest_whole_sentence() -> None:
    """A cut over several sentences can take away the one that held most of the quote.

    Mutation caught: the point losing its source, the cut last sentence
    searched instead, or a quote that names no sentence of the text cited.
    """
    counts = (("barley", 22), ("river", 26), ("window", 72))
    said = [" ".join(f"{word}{i}" for i in range(n)) + "." for word, n in counts]
    text = " ".join(said)
    quote = text[: LATIN[1]]
    assert locate_quote(text, text) is not None
    assert locate_quote(quote, text) is None

    def cited(quoted: str) -> str | None:
        reply = cast("dict[str, dict[str, object]]", json.loads(STRUCTURED_REPLY))
        reply["sections"]["PURPOSE"] = [{"text": "It lists words.", "quote": quoted}]
        result = _run(text, json.dumps(reply), SUMMARY_TYPE_STRUCTURED)
        assert result.sections is not None
        citation = result.sections["PURPOSE"][0].citation
        return None if citation is None else citation.quote

    assert cited(quote) == said[1]
    assert cited(_numbered(LATIN[1])) is None
