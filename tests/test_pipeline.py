# SPDX-License-Identifier: MIT
"""The summary pipeline's contract, against a scripted model (no llama-cpp)."""

from __future__ import annotations

import ast
import json
import logging
import math
import re
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from docsummarizer import language as language_module
from docsummarizer import model_manager
from docsummarizer.model_manager import (
    _AUTO_LANGUAGE_DIRECTIVE,
    _DETAILED_JSON_INSTRUCTION,
    _DETAILED_MAP_INSTRUCTION,
    _QUOTE_CLAUSE,
    _STRUCTURED_JSON_INSTRUCTION,
    _SUMMARY_INSTRUCTIONS,
    CONCLUSIONS_MAX,
    MAP_CONCLUSIONS,
    MAP_POINT_COUNT,
    SECTION_POINT_MAX,
    SUMMARY_TYPE_BRIEF,
    SUMMARY_TYPE_DETAILED,
    SUMMARY_TYPE_STRUCTURED,
    CancelledRun,
    StructuredSummary,
    SummarizationCancelledError,
    Summarizer,
    SummaryPoint,
    SummaryProgress,
    _Request,
    detailed_point_count,
)
from docsummarizer.provenance import SourceSpan, is_verified_match, split_sentences
from tests.pipeline_fakes import (
    DETAILED_CT_REPLY,
    DETAILED_REPLY,
    EMPTY_REPLY,
    ERROR_MARKER,
    JSON_STEPS,
    JSON_SYSTEM_MARK,
    JUNK_REPLY,
    LEVELS_POINT_TOKENS,
    PATHS,
    POOL_MARK,
    QUOTE,
    STRUCTURED_CT_REPLY,
    PipelinePath,
    ScriptLLM,
    answer,
    classify,
    consolidate,
    document,
    fail_json,
    long_document,
    long_points,
    make_summarizer,
    maximal,
    padded,
    short_document,
    steps,
    tokens,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from docsummarizer.model_manager import LanguageSource
    from tests.pipeline_fakes import Call, Respond

_LOG = logging.getLogger(__name__)

# The sampling per path, typed here so the test never reads the code's copy.
_PROSE = {"temperature": 0.3, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.0}
_JSON = {"temperature": 0.1, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.0}
# A Regenerate (seed 1 and up) changes the temperature, on both paths, and nothing else.
_REGENERATE = {"temperature": 1.0}
_EVERY_STEP = JSON_STEPS | {"B1", "BM", "BR", "PP", "F1", "FR", "FS"}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_completion_passes_its_path_sampling_and_seed(seed: int) -> None:
    """Every call states its path's five sampling values, its seed and its budget.

    Mutation caught: a completion relying on llama-cpp-python's default for any
    of the five values, or omitting ``seed``; a Regenerate as cold as the first
    summary on any step, or a first summary as hot as a Regenerate.
    """
    checked = dict.fromkeys(sorted(_EVERY_STEP), 0)
    change = _REGENERATE if seed else {}
    for path in PATHS:
        llm = ScriptLLM(path.respond)
        result = make_summarizer(llm, 4096).summarize_structured(
            path.document(), path.summary_type, seed=seed
        )
        if path.label.endswith("-k"):
            assert result.parts_total > 1, path.label
        found = steps(llm.calls, result.summary_type, result.parts_total)
        for call, step in zip(llm.calls, found, strict=True):
            expected = {**(_JSON if step in JSON_STEPS else _PROSE), **change}
            sent = {key: call.kwargs.get(key) for key in expected}
            assert sent == expected, (path.label, step)
            assert call.kwargs.get("seed") == seed, (path.label, step)
            assert isinstance(call.kwargs.get("max_tokens"), int), (path.label, step)
            checked[step] += 1
    _LOG.info("completions checked per step at seed %s: %s", seed, checked)
    assert min(checked.values()) > 0


def _reply(text: str) -> ScriptLLM:
    return ScriptLLM(lambda _i, _m, _k: text)


_MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def test_complete_reads_finish_reason_on_both_paths(caplog: pytest.LogCaptureFixture) -> None:
    """The completion returns its finish reason, blocking or streamed, and logs a cut.

    Mutation caught: a cut completion returned as bare text, so a summary
    stopped at its token limit reads as complete.
    """
    caplog.set_level(logging.INFO, logger="DocSummarizer")
    seen: list[tuple[str, str | None]] = []
    for finish in ("length", None, "stop"):
        for streamed in (False, True):
            llm = _reply("Cut text")
            llm.finish = lambda _i, reason=finish: reason
            s = make_summarizer(llm, 4096)
            req = _Request("auto", should_cancel=(lambda: False) if streamed else None)
            done = s._complete(req, "J1", _MESSAGES, max_tokens=700)
            assert llm.calls[0].stream is streamed
            assert done.text == "Cut text"
            assert done.finish_reason == finish
            seen.append((f"streamed={streamed}", done.finish_reason))
    cut = [
        r for r in caplog.records if r.getMessage() == "completion hit max_tokens (J1, 700 tokens)"
    ]
    _LOG.info("finish reasons read: %s; cut records: %s", seen, len(cut))
    assert len(seen) == 6
    assert len(cut) == 2


def _sequence(llm: ScriptLLM) -> list[tuple[object, ...]]:
    """What each call asked: messages, budget, seed and response format."""
    return [
        (
            call.messages,
            call.kwargs.get("max_tokens"),
            call.kwargs.get("seed"),
            call.kwargs.get("response_format"),
        )
        for call in llm.calls
    ]


def _entry_point_calls() -> tuple[list[str], list[str]]:
    """The functions in ``model_manager.py``, and each call there to an entry point."""
    source = Path(model_manager.__file__).read_text(encoding="utf-8")
    scanned: list[str] = []
    calls: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef):
            continue
        scanned.append(node.name)
        calls.extend(
            f"{node.name}:{inner.lineno}"
            for inner in ast.walk(node)
            if isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr in {"summarize", "summarize_structured"}
        )
    return scanned, calls


def test_one_definition_per_type() -> None:
    """``summarize`` is ``summarize_structured(...).text`` with the same calls; nothing re-enters.

    Mutation caught: a private step calling back into a public entry point, so a
    nested request overwrites the outer request's state; or ``summarize``
    running its own steps, so the CLI writes prose where the GUI shows points.
    """
    for path in PATHS:
        plain_llm, points_llm = ScriptLLM(path.respond), ScriptLLM(path.respond)
        text = path.document()
        plain = make_summarizer(plain_llm, 4096).summarize(text, path.summary_type)
        points = make_summarizer(points_llm, 4096).summarize_structured(text, path.summary_type)
        assert plain == points.text, path.label
        assert _sequence(plain_llm) == _sequence(points_llm), path.label
    scanned, calls = _entry_point_calls()
    _LOG.info("functions scanned: %s; entry-point calls: %s", scanned, calls)
    assert len(scanned) > 0
    assert calls == []

    llm = ScriptLLM(answer(DETAILED_REPLY))
    result = make_summarizer(llm, 4096).summarize_structured(short_document(), "no-such-type")
    assert result.summary_type == SUMMARY_TYPE_DETAILED
    assert JSON_SYSTEM_MARK in llm.calls[0].messages[0]["content"]
    assert '{"lead":' in llm.calls[0].user


# Brief with k > 1 (its map and reduce), a JSON fallback, and Detailed k = 1.
_SEED_PATHS = ("brief-k", "detailed-1-unusable", "detailed-1")


def test_seed_zero_resets_once_before_the_first_completion() -> None:
    """Seed 0 resets the model once, before the first completion; seed n >= 1 never does.

    Mutation caught: a reset per step or per part (the warm cache is thrown
    away mid-request), none at seed 0 (the first summary of a document depends
    on whatever ran before it), or a call sampling at another seed.
    """
    runs = 0
    for path in (p for p in PATHS if p.label in _SEED_PATHS):
        for seed, resets in ((0, [0]), (2, [])):
            for structured in (False, True):
                llm = ScriptLLM(path.respond)
                s = make_summarizer(llm, 4096)
                if structured:
                    _ = s.summarize_structured(path.document(), path.summary_type, seed=seed)
                else:
                    _ = s.summarize(path.document(), path.summary_type, seed=seed)
                label = (path.label, seed, structured)
                assert llm.resets == resets, label
                assert {call.kwargs.get("seed") for call in llm.calls} == {seed}, label
                runs += 1
    _LOG.info("seed runs checked: %s", runs)
    assert runs == len(_SEED_PATHS) * 4


def test_reentry_raises_runtime_error() -> None:
    """An entry point called while a request runs on the same summarizer raises.

    Mutation caught: a nested request allowed to start, replacing the open
    request's cancel check, language and stats.
    """
    refused: list[str] = []
    owner: list[Summarizer] = []

    def respond(
        index: int, _messages: Sequence[Mapping[str, str]], _kw: Mapping[str, object]
    ) -> str:
        if index == 0:
            try:
                _ = owner[0].summarize_structured("A nested document.", SUMMARY_TYPE_BRIEF)
            except RuntimeError as exc:
                refused.append(str(exc))
        return f"Prose summary {index}."

    llm = ScriptLLM(respond)
    owner.append(make_summarizer(llm, 4096))
    assert owner[0].summarize(short_document(), SUMMARY_TYPE_BRIEF) == "Prose summary 0."
    _LOG.info("nested entries refused: %s", refused)
    assert len(refused) == 1
    assert len(llm.calls) == 1
    # The request is closed on return, so the next one runs.
    assert owner[0].summarize(short_document(), SUMMARY_TYPE_BRIEF) == "Prose summary 1."


def _failures_before(path: PipelinePath, calls: Sequence[Call], k: int, j: int) -> int:
    """Parts failed before call ``j`` (1-based): passes that a prose retry follows."""
    found = steps(calls, path.summary_type, k)
    return sum(
        1
        for i, (step, then) in enumerate(pairwise(found))
        if i < j - 1 and step in {"J1", "JM"} and then in {"PP", "F1"}
    )


def _is_json(call: Call) -> bool:
    return JSON_SYSTEM_MARK in call.messages[0]["content"]


def _cancelled_at(path: PipelinePath, j: int) -> tuple[ScriptLLM, Summarizer, CancelledRun]:
    """Run ``path`` with the Stop flag set during call ``j`` (1-based)."""
    flag: list[bool] = []

    def respond(index: int, messages: Sequence[Mapping[str, str]], kw: Mapping[str, object]) -> str:
        if index == j - 1:
            flag.append(True)
        return path.respond(index, messages, kw)

    llm = ScriptLLM(respond)
    s = make_summarizer(llm, 4096)
    with pytest.raises(SummarizationCancelledError) as caught:
        _ = s.summarize_structured(
            path.document(), path.summary_type, should_cancel=lambda: bool(flag), seed=3
        )
    result = caught.value.result
    assert isinstance(result, CancelledRun), (path.label, j)
    return llm, s, result


def test_no_call_after_cancel_on_every_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop during any call starts no further call, on every path, the fallback included.

    The cancellation carries a ``CancelledRun`` with the request's language,
    part count, the parts failed so far and the calls made.

    Mutation caught: the fallback dropping ``should_cancel``, or a cancel check
    kept on the instance, where a nested call overwrites it.
    """
    resolves: list[str | None] = []
    resolve = model_manager._resolve_output_language

    def spy(requested: str | None, text: str) -> tuple[str, LanguageSource]:
        resolves.append(requested)
        return resolve(requested, text)

    monkeypatch.setattr(model_manager, "_resolve_output_language", spy)
    runs = expected = 0
    for path in PATHS:
        reference = ScriptLLM(path.respond)
        done = make_summarizer(reference, 4096).summarize_structured(
            path.document(), path.summary_type
        )
        expected += len(reference.calls)
        for j in range(1, len(reference.calls) + 1):
            resolves.clear()
            llm, s, stopped = _cancelled_at(path, j)
            label = (path.label, j)
            assert len(llm.calls) == j, label
            assert stopped.language == done.language, label
            assert stopped.parts_total == done.parts_total, label
            failed = _failures_before(path, reference.calls, done.parts_total, j)
            assert stopped.parts_failed == failed, label
            assert stopped.run_stats.calls == j, label
            assert {call.kwargs.get("seed") for call in llm.calls} == {3}, label
            assert len(resolves) == 1, label
            assert not hasattr(s, "_cancel_check"), label
            assert not hasattr(s, "_language"), label
            runs += 1
    _LOG.info("cancelled runs (paths x call): %s of %s", runs, expected)
    assert runs == expected
    assert runs > 0


def test_cancel_between_an_unusable_single_pass_and_its_fallback_starts_no_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop set after J1's answer proves unusable stops before F1 runs.

    Mutation caught: the fallback's first call skipping the cancel check.
    """
    flag: list[bool] = []
    parse = model_manager.parse_structured_json

    def parse_then_stop(raw: str) -> dict[str, object] | None:
        flag.append(True)
        return parse(raw)

    monkeypatch.setattr(model_manager, "parse_structured_json", parse_then_stop)
    llm = ScriptLLM(answer(JUNK_REPLY))
    with pytest.raises(SummarizationCancelledError) as caught:
        _ = make_summarizer(llm, 4096).summarize_structured(
            short_document(), SUMMARY_TYPE_DETAILED, should_cancel=lambda: bool(flag)
        )
    stopped = caught.value.result
    _LOG.info("calls before the stop: %s; result: %s", len(llm.calls), stopped)
    assert len(llm.calls) == 1
    assert isinstance(stopped, CancelledRun)
    assert stopped.parts_failed == 1
    assert stopped.run_stats.calls == 1


def test_cancelled_and_fallback_run_stats_count_calls() -> None:
    """A stopped run counts the calls it made; a fallback counts the JSON and prose calls.

    Mutation caught: a cancelled run with no stats, or a fallback whose calls
    run outside the request's accumulator.
    """
    flag: list[bool] = []

    def respond(index: int, messages: Sequence[Mapping[str, str]], kw: Mapping[str, object]) -> str:
        flag.append(True)
        return answer(DETAILED_REPLY)(index, messages, kw)

    with pytest.raises(SummarizationCancelledError) as caught:
        _ = make_summarizer(ScriptLLM(respond), 4096).summarize_structured(
            long_document(), SUMMARY_TYPE_DETAILED, should_cancel=lambda: bool(flag)
        )
    stopped = caught.value.result
    assert isinstance(stopped, CancelledRun)
    assert stopped.run_stats.calls == 1

    llm = ScriptLLM(answer(JUNK_REPLY))
    result = make_summarizer(llm, 4096).summarize_structured(long_document(), SUMMARY_TYPE_DETAILED)
    json_calls = sum(1 for call in llm.calls if _is_json(call))
    prose_calls = len(llm.calls) - json_calls
    _LOG.info("fallback: %s JSON calls, %s prose calls", json_calls, prose_calls)
    assert result.degraded
    assert json_calls == result.parts_total > 1
    assert prose_calls > 0
    assert result.run_stats is not None
    assert result.run_stats.calls == json_calls + prose_calls


# §9.5's output budgets T(s), typed here so the test never reads the code's table.
# A Detailed single pass asks for 256 tokens per point, plus one for the lead.
_T_PROSE = {"B1": 1024, "BM": 1024, "BR": 1024, "PP": 512, "FR": 512, "F1": 1024, "FS": 1024}
_T_JSON = {
    ("JM", SUMMARY_TYPE_DETAILED): 1024,
    ("J1", SUMMARY_TYPE_STRUCTURED): 3072,
    ("JM", SUMMARY_TYPE_STRUCTURED): 3072,
    ("CG", SUMMARY_TYPE_DETAILED): 512,
    ("CT", SUMMARY_TYPE_DETAILED): 512,
    ("CG", SUMMARY_TYPE_STRUCTURED): 1024,
    ("CT", SUMMARY_TYPE_STRUCTURED): 1024,
}
_SCAFFOLD = {False: 560, True: 910}  # prose, JSON (§8.5)
_MIN_INPUT = 512


def _points_for(document_tokens: int) -> int:
    """§9.7.1's N, typed here: 3 below 8,000 tokens, 5 up to 32,000, then 7."""
    if document_tokens < 8000:
        return 3
    return 5 if document_tokens <= 32000 else 7


def _expected_max_tokens(step: str, summary_type: str, n_ctx: int, n: int) -> int:
    is_json = step in JSON_STEPS
    if (step, summary_type) == ("J1", SUMMARY_TYPE_DETAILED):
        wanted = 256 * (n + 1)
    else:
        wanted = _T_JSON[step, summary_type] if is_json else _T_PROSE[step]
    return min(wanted, n_ctx - _SCAFFOLD[is_json] - _MIN_INPUT)


def test_every_call_fits_and_carries_its_step_budget() -> None:
    """Every completion fits the window and asks for its own step's output budget.

    Mutation caught: a step passing a fixed ``max_tokens``, or an input floor
    letting prompt + output exceed ``n_ctx``.
    """
    checked = 0
    for n_ctx in (4096, 8192, 16384):
        for path in PATHS:
            llm = ScriptLLM(path.respond)
            s = make_summarizer(llm, n_ctx)
            text = path.document()
            n = _points_for(_token_count(text.strip()))
            result = s.summarize_structured(text, path.summary_type)
            for call in llm.calls:
                step = classify(call, result.summary_type, result.parts_total)
                max_tokens = call.kwargs["max_tokens"]
                assert isinstance(max_tokens, int)
                where = (n_ctx, path.label, step)
                expected = _expected_max_tokens(step, result.summary_type, n_ctx, n)
                assert max_tokens == expected, where
                assert call.prompt_tokens + max_tokens <= n_ctx, where
                checked += 1
    _LOG.info("calls checked: %s", checked)
    assert checked > 0

    # §9.5's derived invariants: a part that fit its JSON step fits the prose
    # retry, and every reduce group holds at least two partials.
    for n_ctx in range(4096, 32769, 1024):
        s = make_summarizer(ScriptLLM(answer(JUNK_REPLY)), n_ctx)
        for summary_type in (SUMMARY_TYPE_DETAILED, SUMMARY_TYPE_STRUCTURED):
            assert s._input_budget("PP", summary_type, 3) >= s._input_budget("JM", summary_type, 3)
            assert s._input_budget("F1", summary_type, 3) >= s._input_budget("J1", summary_type, 3)
            pp_out = s._max_tokens("PP", summary_type, 3)
            assert s._input_budget("FR", summary_type, 3) >= 2 * pp_out, n_ctx
        br_out = s._max_tokens("BR", SUMMARY_TYPE_BRIEF, 3)
        assert s._input_budget("BR", SUMMARY_TYPE_BRIEF, 3) >= 2 * br_out, n_ctx


def _document_parts(llm: ScriptLLM, step: str, summary_type: str, k: int) -> list[str]:
    """The document text of each ``step`` call, in call order."""
    return [
        call.user.split("Document:\n", 1)[1].rsplit("\n\n", 1)[0]
        for call in llm.calls
        if classify(call, summary_type, k) == step
    ]


def _token_count(text: str) -> int:
    return len(tokens(text.encode("utf-8")))


def test_parts_cut_at_the_map_budget() -> None:
    """Parts are cut at the map step's budget, and a document fitting one map part is halved.

    Mutation caught: a document longer than its single pass but within one map
    part run as one call, cut at a headroom-shrunk half that leaves a small
    third part, or cut at the single pass's smaller budget (``min`` with J1's),
    which costs the long document an extra map call.
    """
    # A long document: as many parts as the map budget, less the cut headroom, needs.
    llm = ScriptLLM(answer(DETAILED_REPLY))
    s = make_summarizer(llm, 8192)
    text = document(1500)
    doc_tokens = _token_count(text)
    n = _points_for(doc_tokens)
    single = s._input_budget("J1", SUMMARY_TYPE_DETAILED, n)
    budget = s._input_budget("JM", SUMMARY_TYPE_DETAILED, 3)
    expected = math.ceil(doc_tokens / (budget * model_manager._CHUNK_HEADROOM))
    # Cutting at the single pass's smaller budget would need more parts.
    at_single = math.ceil(doc_tokens / (single * model_manager._CHUNK_HEADROOM))
    result = s.summarize_structured(text, SUMMARY_TYPE_DETAILED)
    parts = _document_parts(llm, "JM", SUMMARY_TYPE_DETAILED, result.parts_total)
    _LOG.info(
        "long: %s tokens, N %s, map budget %s (J1 %s), expected %s (at J1 %s), k %s, parts %s",
        doc_tokens,
        n,
        budget,
        single,
        expected,
        at_single,
        len(parts),
        [_token_count(part) for part in parts],
    )
    assert at_single > expected
    assert len(parts) == result.parts_total == expected
    assert all(_token_count(part) <= budget for part in parts)

    # A single pass asking for more points leaves less input than one map part,
    # so a document between the two budgets is halved: exactly two map calls.
    llm = ScriptLLM(answer(DETAILED_REPLY))
    s = make_summarizer(llm, 16384)
    text = document(595)
    doc_tokens = _token_count(text)
    n = _points_for(doc_tokens)
    single = s._input_budget("J1", SUMMARY_TYPE_DETAILED, n)
    budget = s._input_budget("JM", SUMMARY_TYPE_DETAILED, 3)
    assert n == 5
    assert single < doc_tokens <= budget, (single, doc_tokens, budget)
    result = s.summarize_structured(text, SUMMARY_TYPE_DETAILED)
    parts = _document_parts(llm, "JM", SUMMARY_TYPE_DETAILED, result.parts_total)
    sentence = max(_token_count(part) for part in text.split(". "))
    _LOG.info(
        "half: %s tokens between %s and %s, k %s, parts %s",
        doc_tokens,
        single,
        budget,
        len(parts),
        [_token_count(part) for part in parts],
    )
    assert len(parts) == result.parts_total == 2
    assert all(_token_count(part) <= math.ceil(doc_tokens / 2) + sentence for part in parts)
    assert "".join(parts).replace(" ", "") == text.replace(" ", "")

    # A text with no sentence boundary (one unbroken CJK run) is cut at its middle.
    unbroken = "字" * 11
    assert model_manager._halves(unbroken) == [(unbroken[:6], 0), (unbroken[6:], 6)]


def _max_items(node: object, key: str = "") -> dict[str, int]:
    """Each bounded array in a JSON schema: its property name -> ``maxItems``."""
    found: dict[str, int] = {}
    if not isinstance(node, dict):
        return found
    fields = cast("dict[str, object]", node)
    bound = fields.get("maxItems")
    if isinstance(bound, int):
        found[key] = bound
    for name, value in fields.items():
        found.update(_max_items(value, key if name in {"properties", "items"} else name))
    return found


def _schema(call: Call) -> object:
    """The schema ``call`` passed in its ``response_format``."""
    return cast("dict[str, object]", call.kwargs["response_format"])["schema"]


def _bounds(call: Call) -> dict[str, int]:
    """The ``maxItems`` bounds of the schema ``call`` passed in its ``response_format``."""
    return _max_items(_schema(call))


def _filled(template: str, n: int, conclusions: int) -> str:
    return (
        template.replace("{N}", str(n))
        .replace("{S}", str(SECTION_POINT_MAX))
        .replace("{C}", str(conclusions))
    )


def _overflow(summary_type: str) -> str:
    """A reply carrying more points, and more per section, than any bound allows."""
    point = {"text": "The mill reports a day.", "quote": QUOTE}
    if summary_type == SUMMARY_TYPE_DETAILED:
        return json.dumps({"lead": "The mill grinds barley.", "points": [point] * 9})
    sections = {name: [point] * 9 for name in ("PURPOSE", "METHOD", "RESULTS")}
    return json.dumps({"sections": {**sections, "CONCLUSIONS": [{"text": "Busy."}] * 9}})


def test_point_counts_and_schema_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """N scales with the document's tokens; each JSON step's schema and text ask for its count.

    Mutation caught: N read from the character count, a schema without its
    ``maxItems``, a map part asking for N or for ``CONCLUSIONS_MAX``
    conclusions, or the code keeping the model's overflow.
    """
    assert [detailed_point_count(t) for t in (7999, 8000, 32000, 32001)] == [3, 5, 5, 7]

    counted: list[str] = []
    count = Summarizer._count_tokens

    def spy(self: Summarizer, text: str) -> int:
        counted.append(text)
        return count(self, text)

    monkeypatch.setattr(Summarizer, "_count_tokens", spy)
    # Above 8,000 characters but below 8,000 tokens, then above 8,000 tokens.
    for sentences, n in ((300, 3), (400, 5)):
        text = document(sentences)
        assert len(text) >= 8000
        for summary_type in (SUMMARY_TYPE_DETAILED, SUMMARY_TYPE_STRUCTURED):
            counted.clear()
            llm = ScriptLLM(answer(_overflow(summary_type)))
            result = make_summarizer(llm, 16384).summarize_structured(f" {text} ", summary_type)
            label = (sentences, summary_type)
            _LOG.info(
                "%s: tokens %s, J1 bounds %s", label, _token_count(text), _bounds(llm.calls[0])
            )
            assert counted[0] == text, label
            assert result.parts_total == 1
            assert len(llm.calls) == 1, label
            if summary_type == SUMMARY_TYPE_DETAILED:
                assert _bounds(llm.calls[0]) == {"points": n}, label
                assert llm.calls[0].user.startswith(_filled(_DETAILED_JSON_INSTRUCTION, n, 3))
                assert len(result.points) == n, label
            else:
                sections = dict.fromkeys(("PURPOSE", "METHOD", "RESULTS"), SECTION_POINT_MAX)
                assert _bounds(llm.calls[0]) == {**sections, "CONCLUSIONS": CONCLUSIONS_MAX}
                user = llm.calls[0].user
                assert user.startswith(_filled(_STRUCTURED_JSON_INSTRUCTION, n, CONCLUSIONS_MAX))
                assert result.sections is not None
                kept = {name: len(points) for name, points in result.sections.items()}
                assert kept == {**sections, "CONCLUSIONS": CONCLUSIONS_MAX}, label
    assert "{N}" in _DETAILED_JSON_INSTRUCTION
    assert "{S}" in _STRUCTURED_JSON_INSTRUCTION
    assert "{C}" in _STRUCTURED_JSON_INSTRUCTION

    # Each map part asks for MAP_POINT_COUNT points and MAP_CONCLUSIONS
    # conclusions; consolidation for N ids, or SECTION_POINT_MAX ids per section
    # and 1 to CONCLUSIONS_MAX conclusions. Consolidation answers with a map
    # reply (unusable: the deterministic pick), then with an overflowing choice.
    n = detailed_point_count(_token_count(long_document()))
    for summary_type in (SUMMARY_TYPE_DETAILED, SUMMARY_TYPE_STRUCTURED):
        for ct_reply in (_overflow(summary_type), _overflow_choice(summary_type)):
            _check_map_and_consolidation_bounds(summary_type, ct_reply, n)


def _overflow_choice(summary_type: str) -> str:
    """A consolidation answer choosing more ids, and writing more conclusions, than kept."""
    if summary_type == SUMMARY_TYPE_DETAILED:
        return json.dumps({"lead": "The mill grinds barley.", "select": list(range(30))})
    ids = {name: list(range(30)) for name in ("PURPOSE", "METHOD", "RESULTS")}
    return json.dumps({"sections": ids, "conclusions": ["Busy."] * 9})


def _check_map_and_consolidation_bounds(summary_type: str, ct_reply: str, n: int) -> None:
    llm = ScriptLLM(consolidate(_overflow(summary_type), ct_reply))
    result = make_summarizer(llm, 4096).summarize_structured(long_document(), summary_type)
    k = result.parts_total
    found = steps(llm.calls, summary_type, k)
    groups = found.count("CG")
    assert k > 1
    # An overflowing Structured pool is consolidated in groups before CT.
    assert found == ["JM"] * k + ["CG"] * groups + ["CT"], found
    sections = dict.fromkeys(("PURPOSE", "METHOD", "RESULTS"), SECTION_POINT_MAX)
    if summary_type == SUMMARY_TYPE_DETAILED:
        expected, expected_ct = {"points": MAP_POINT_COUNT}, {"select": n}
        template = _DETAILED_MAP_INSTRUCTION
    else:
        expected = {**sections, "CONCLUSIONS": MAP_CONCLUSIONS}
        expected_ct = {**sections, "conclusions": CONCLUSIONS_MAX}
        template = _STRUCTURED_JSON_INSTRUCTION
    ct = llm.calls[-1]
    _LOG.info(
        "%s: %s JM bounds %s; CT bounds %s", summary_type, k, _bounds(llm.calls[0]), _bounds(ct)
    )
    for call in llm.calls[:k]:
        assert _bounds(call) == expected, summary_type
        assert call.user.startswith(_filled(template, MAP_POINT_COUNT, MAP_CONCLUSIONS))
    for call in llm.calls[k:]:
        assert _bounds(call) == expected_ct, summary_type
    assert len(result.points) <= n
    if summary_type == SUMMARY_TYPE_DETAILED:
        assert len(result.points) == n, ct_reply
        return
    schema = cast("dict[str, dict[str, dict[str, object]]]", _schema(ct))
    assert schema["properties"]["conclusions"]["minItems"] == 1
    assert result.sections is not None
    for name, points in result.sections.items():
        assert len(points) <= (CONCLUSIONS_MAX if name == "CONCLUSIONS" else SECTION_POINT_MAX)
    assert 1 <= len(result.sections["CONCLUSIONS"]) <= CONCLUSIONS_MAX


def test_only_a_detailed_map_part_is_asked_for_points_from_end_to_end() -> None:
    """A Detailed map part's prompt names its beginning, middle and end; the single pass's does not.

    Mutation caught: the map text used for the single pass, the single pass's
    text for a map part, or Structured's map text changed with Detailed's.
    """
    stretches = ("beginning", "middle", "end", "in document order")

    def asked(text: str, summary_type: str, reply: str) -> list[str]:
        llm = ScriptLLM(consolidate(reply, DETAILED_CT_REPLY))
        result = make_summarizer(llm, 4096).summarize_structured(text, summary_type)
        found = steps(llm.calls, summary_type, result.parts_total)
        return [
            call.user.split("\n\nDocument:\n")[0]
            for call, step in zip(llm.calls, found, strict=True)
            if step in {"J1", "JM"}
        ]

    single = (
        "Summarize the document as a JSON object of the form "
        '{"lead": "<one-sentence overview>", "points": [{"text": "<key point>", '
        '"quote": "<verbatim supporting sentence from the document>"}]}. '
        "Provide exactly 3 points, each with a verbatim quote."
    )
    assert asked(short_document(), SUMMARY_TYPE_DETAILED, DETAILED_REPLY) == [single]
    maps = asked(long_document(), SUMMARY_TYPE_DETAILED, DETAILED_REPLY)
    assert len(maps) > 1
    assert set(maps) == {_filled(_DETAILED_MAP_INSTRUCTION, MAP_POINT_COUNT, MAP_CONCLUSIONS)}
    places = [maps[0].rfind(word) for word in stretches[:3]]
    assert -1 not in places
    assert places == sorted(places)
    assert stretches[3] in maps[0]
    # The form holds one point per stretch, as many as a part is asked for.
    assert _DETAILED_MAP_INSTRUCTION.count('"quote"') == MAP_POINT_COUNT
    structured = asked(long_document(), SUMMARY_TYPE_STRUCTURED, _overflow(SUMMARY_TYPE_STRUCTURED))
    expected = _filled(_STRUCTURED_JSON_INSTRUCTION, MAP_POINT_COUNT, MAP_CONCLUSIONS)
    assert set(structured) == {expected}
    assert not any(word in expected for word in stretches[1:2] + stretches[3:])


_UNUSABLE = (("parse", answer(JUNK_REPLY)), ("empty", answer(EMPTY_REPLY)), ("error", fail_json))


def test_single_pass_unusable_classes_fall_back_once(caplog: pytest.LogCaptureFixture) -> None:
    """An unusable single pass, in each class, falls back once to the prose text of its shape.

    Mutation caught: the fallback re-running a whole-document request, or
    swallowing a second exception, or logging the exception's message.
    """
    assert "{N}" in _SUMMARY_INSTRUCTIONS[SUMMARY_TYPE_DETAILED]
    assert "{S}" in _SUMMARY_INSTRUCTIONS[SUMMARY_TYPE_STRUCTURED]
    assert "{C}" in _SUMMARY_INSTRUCTIONS[SUMMARY_TYPE_STRUCTURED]
    text = document(400)  # N = 5, one part at 16384
    assert detailed_point_count(_token_count(text)) == 5
    for reason, respond in _UNUSABLE:
        for summary_type in (SUMMARY_TYPE_DETAILED, SUMMARY_TYPE_STRUCTURED):
            caplog.clear()
            llm = ScriptLLM(respond)
            with caplog.at_level(logging.INFO):
                result = make_summarizer(llm, 16384).summarize_structured(text, summary_type)
            label = (reason, summary_type)
            found = steps(llm.calls, summary_type, result.parts_total)
            _LOG.info("%s: steps %s", label, found)
            assert found == ["J1", "F1"], label
            instruction = _filled(_SUMMARY_INSTRUCTIONS[summary_type], 5, CONCLUSIONS_MAX)
            assert llm.calls[1].user.startswith(f"{instruction}\n\nDocument:\n{text}"), label
            assert result.degraded_reason == reason, label
            assert result.points == [], label
            assert result.sections is None, label
            assert result.parts_failed == result.parts_total == 1, label
            records = [(r.getMessage(), r.exc_text, str(r.exc_info)) for r in caplog.records]
            assert not any(ERROR_MARKER in str(record) for record in records), label
            if reason == "error":
                named = [m for m, _, _ in records if "RuntimeError" in m]
                _LOG.info("error records: %s", named)
                assert len(named) == 1, records
                assert "(error: RuntimeError)" in named[0]

    # A second exception, from the fallback itself, propagates: no third call.
    def fail_all(_index: int, _m: Sequence[Mapping[str, str]], _k: Mapping[str, object]) -> str:
        raise RuntimeError(ERROR_MARKER)

    llm = ScriptLLM(fail_all)
    with pytest.raises(RuntimeError, match="error message"):
        _ = make_summarizer(llm, 16384).summarize_structured(text, SUMMARY_TYPE_DETAILED)
    assert [classify(call, SUMMARY_TYPE_DETAILED, 1) for call in llm.calls] == ["J1", "F1"]


# Consolidation: the pool, its ids and the deterministic pick (§9.7.3-§9.7.7).
_SPREAD_N_CTX = 4928  # cuts document(1500) (N = 7) into 14 map parts


def _body(user: str) -> str:
    return user.split("Document:\n", 1)[1].rsplit("\n\n", 1)[0]


def _tagged(part: int, user: str, summary_type: str) -> str:
    """A map answer whose points name ``part`` and quote its first sentences."""
    body = _body(user)
    quotes = [body[start:end] for start, end in split_sentences(body)[:3]]
    points = [{"text": f"Part {part} point {j}.", "quote": q} for j, q in enumerate(quotes)]
    if summary_type == SUMMARY_TYPE_DETAILED:
        return json.dumps({"lead": f"Part {part} lead.", "points": points})
    sections = {name: [points[j]] for j, name in enumerate(("PURPOSE", "METHOD", "RESULTS"))}
    return json.dumps({"sections": {**sections, "CONCLUSIONS": [{"text": f"Part {part} ends."}]}})


def _part_of(point: object) -> int:
    return int(cast("SummaryPoint", point).text.split()[1])


def _pooled_run(
    monkeypatch: pytest.MonkeyPatch, summary_type: str, ct_reply: str, text: str, n_ctx: int
) -> tuple[StructuredSummary, model_manager._Pool, ScriptLLM]:
    """One run whose map parts answer with tagged points and consolidation with ``ct_reply``."""
    pools: list[model_manager._Pool] = []
    build = model_manager._build_pool

    def spy(mapped: Sequence[StructuredSummary | str], points: int) -> model_manager._Pool:
        pools.append(build(mapped, points))
        return pools[-1]

    def respond(index: int, messages: Sequence[Mapping[str, str]], _k: Mapping[str, object]) -> str:
        user = messages[-1]["content"]
        return ct_reply if POOL_MARK in user else _tagged(index, user, summary_type)

    monkeypatch.setattr(model_manager, "_build_pool", spy)
    llm = ScriptLLM(respond)
    result = make_summarizer(llm, n_ctx).summarize_structured(text, summary_type)
    assert len(pools) == 1
    return result, pools[0], llm


def test_points_spread_over_all_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A long document's points come from its whole length, first part to last.

    Mutation caught: taking each part's first point in turn from the start
    (round-robin), so the end of the document never contributes.
    """
    text = document(1500)
    result, _, _ = _pooled_run(monkeypatch, SUMMARY_TYPE_DETAILED, JUNK_REPLY, text, _SPREAD_N_CTX)
    parts = [_part_of(point) for point in result.points]
    _LOG.info("k %s, N %s; consolidation unusable: parts %s", result.parts_total, 7, parts)
    assert result.parts_total == 14
    assert detailed_point_count(_token_count(text)) == 7
    assert parts == [0, 2, 4, 7, 9, 11, 13]
    assert all(point.citation is not None for point in result.points)
    assert result.lead == "Part 0 lead."

    # 3 valid ids, plus out-of-range, negative, repeated and non-integer ones.
    select: list[object] = [4, 22, 41, 999, -1, 22, "4", True, 2.0]
    reply = json.dumps({"lead": "The whole record.", "select": select})
    result, pool, _ = _pooled_run(monkeypatch, SUMMARY_TYPE_DETAILED, reply, text, _SPREAD_N_CTX)
    # Kept: ids 4, 22, 41 (parts 1, 7, 13); topped up over parts 0, 4, 9, 13.
    chosen = [pool.selectable[i] for i in (0, 4, 12, 22, 27, 39, 41)]
    _LOG.info("selected %s: parts %s", select, [_part_of(p) for p in result.points])
    assert len(result.points) == 7
    assert all(got is pool.entries[i].point for got, i in zip(result.points, chosen, strict=True))
    assert result.lead == "The whole record."


_DETAILED_CHOICES: dict[str, dict[str, object]] = {
    "valid": {"lead": "Whole.", "select": [0, 1]},
    "out-of-pool": {"lead": "Whole.", "select": [999, -3]},
    "duplicate": {"lead": "Whole.", "select": [1, 1, 1]},
    "overflowing": {"lead": "Whole.", "select": list(range(60))},
    "empty": {"lead": "", "select": []},
    "no lead": {"lead": "", "select": [2]},
}
_STRUCTURED_CHOICES: dict[str, dict[str, object]] = {
    "valid": {"sections": {"PURPOSE": [0], "METHOD": [1], "RESULTS": [2]}, "conclusions": ["C."]},
    "wrong-section": {
        "sections": {"PURPOSE": [1, 2], "METHOD": [], "RESULTS": []},
        "conclusions": [],
    },
    "out-of-pool": {"sections": {"PURPOSE": [999]}, "conclusions": ["C."]},
    "duplicate": {
        "sections": {"PURPOSE": [0, 0], "METHOD": [0], "RESULTS": [2]},
        "conclusions": [],
    },
    "overflowing": {
        "sections": {name: list(range(60)) for name in ("PURPOSE", "METHOD", "RESULTS")},
        "conclusions": ["C."] * 9,
    },
    "empty": {"sections": {}, "conclusions": []},
}


def _check_chosen_from_pool(result: StructuredSummary, pool: model_manager._Pool) -> None:
    """Every chosen point is the pool's own object, in its own section."""
    pooled = {id(entry.point): entry for entry in pool.entries}
    sections = result.sections or {}
    chosen = [(None, p) for p in result.points] + [
        (name, p) for name, points in sections.items() if name != "CONCLUSIONS" for p in points
    ]
    for section, point in chosen:
        entry = pooled[id(point)]
        assert entry.point is point
        assert entry.section == section


def test_consolidation_keeps_pool_points(monkeypatch: pytest.MonkeyPatch) -> None:
    """Consolidation only chooses: every kept point is a pool point, text and citation unchanged.

    Mutation caught: a consolidation that rewrites points, keeps an invalid id,
    or sends a quote to the model.
    """
    text = long_document()
    n = detailed_point_count(_token_count(text))
    cases: list[str] = []
    for summary_type, choices in (
        (SUMMARY_TYPE_DETAILED, _DETAILED_CHOICES),
        (SUMMARY_TYPE_STRUCTURED, _STRUCTURED_CHOICES),
    ):
        for case, choice in choices.items():
            result, pool, llm = _pooled_run(
                monkeypatch, summary_type, json.dumps(choice), text, 4096
            )
            label = (summary_type, case)
            cases.append(f"{summary_type}/{case}")
            _check_chosen_from_pool(result, pool)
            ct = [call for call in llm.calls if POOL_MARK in call.user]
            assert len(ct) == 1, label
            quotes = {e.point.citation.quote for e in pool.entries if e.point.citation}
            assert quotes, label
            assert not any(q in m["content"] for q in quotes for m in ct[0].messages), label
            lines = ct[0].user.split(POOL_MARK, 1)[1].rsplit("\n\n", 1)[0].splitlines()
            assert all(line.startswith(("[", "context: ")) for line in lines), label
            if summary_type == SUMMARY_TYPE_DETAILED:
                assert len(result.points) == n, label
                # The first part's lead where consolidation wrote none or chose nothing.
                kept_lead = case in {"valid", "duplicate", "overflowing"}
                assert result.lead == ("Whole." if kept_lead else "Part 0 lead."), label
            else:
                assert result.sections is not None
                assert 1 <= len(result.sections["CONCLUSIONS"]) <= CONCLUSIONS_MAX, label
    _LOG.info("consolidation cases run: %s", cases)

    # Uncited points are selectable only while a group's cited points are fewer than it keeps.
    span = SourceSpan(0, 5, "Entry", 1.0)
    cited = [SummaryPoint(f"cited {i}", span) for i in range(3)]
    loose = SummaryPoint("uncited")
    few = model_manager._make_structured(SUMMARY_TYPE_DETAILED, "L", [*cited[:2], loose], None)
    enough = model_manager._make_structured(SUMMARY_TYPE_DETAILED, "L", [*cited, loose], None)
    assert model_manager._build_pool([few, "partial"], 3).selectable == [0, 1, 2]
    assert model_manager._build_pool([enough, "partial"], 3).selectable == [0, 1, 2]
    assert model_manager._build_pool([enough], 4).selectable == [0, 1, 2, 3]
    structured = model_manager._make_structured(
        SUMMARY_TYPE_STRUCTURED, None, [], {"PURPOSE": [*cited, loose], "METHOD": [loose]}
    )
    pool = model_manager._build_pool([structured], 7)
    assert [pool.entries[i].point.text for i in pool.selectable] == [
        "cited 0",
        "cited 1",
        "cited 2",
        "uncited",
    ]
    assert pool.entries[pool.selectable[-1]].section == "METHOD"


# The spread: a choice the model took from the first parts reaches every third (§9.7.5).
_GROUPED_SENTENCES = 200  # document(200) at n_ctx 4096: 11 Structured parts
_GROUPED_POINT_TOKENS = 90  # their pool needs two groups, the first past the first third
_SECTIONS = {"P": "PURPOSE", "M": "METHOD", "R": "RESULTS", "D": None}


def _spots(spots: Sequence[str]) -> tuple[model_manager._Pool, _Request]:
    """A pool of one unit per spot, and its request.

    ``R2`` is a cited RESULTS point in the document's last third, ``D0u`` an
    uncited Detailed one in its first.
    """
    req = _Request("auto", length=300, point_count=5)
    units: list[StructuredSummary | str] = []
    for i, spot in enumerate(spots):
        section, third = _SECTIONS[spot[0]], int(spot[1])
        span = None if spot.endswith("u") else SourceSpan(100 * third + i, 299, "Entry", 1.0)
        point = SummaryPoint(f"{spot} number {i}", span)
        req.thirds[id(point)] = third
        units.append(
            model_manager._make_structured(SUMMARY_TYPE_DETAILED, "L", [point], None)
            if section is None
            else model_manager._make_structured(
                SUMMARY_TYPE_STRUCTURED, None, [], {section: [point]}
            )
        )
    return model_manager._build_pool(units, req.point_count), req


def _consolidated(
    pool: model_manager._Pool, req: _Request, picks: Sequence[int]
) -> StructuredSummary:
    """What consolidation returns when the model picks the pool entries ``picks``."""
    ids: dict[str | None, list[int]] = {name: [] for name in _SECTIONS.values()}
    for entry in picks:
        ids[pool.entries[entry].section].append(pool.selectable.index(entry))
    result = (
        model_manager._consolidated_detailed({"lead": "L", "select": ids[None]}, pool, req)
        if any(entry.section is None for entry in pool.entries)
        else model_manager._consolidated_structured(
            {"sections": ids, "conclusions": ["C."]}, pool, req
        )
    )
    assert result is not None
    return result


def _kept(pool: model_manager._Pool, result: StructuredSummary) -> list[int]:
    """The pool entries ``result`` holds, by identity, in the order it holds them."""
    at = {id(entry.point): i for i, entry in enumerate(pool.entries)}
    return [at[id(point)] for point in _result_points(result) if id(point) in at]


_SPREADS: dict[str, tuple[list[str], list[int], list[int]]] = {
    "a third with no candidate is left out": (["R0", "R0", "R0", "R1"], [0, 1, 2], [0, 1, 3]),
    "nothing to bring in": (["R0", "R0", "R0"], [0, 1, 2], [0, 1, 2]),
    "uncited never replaces cited": (["R0", "R0", "R1u", "R2u"], [0, 1], [0, 1]),
    "uncited leaves before cited": (
        ["D0u", "D0", "D0", "D1", "D1u", "D2"],
        [4, 0, 1, 3, 2],
        [1, 2, 3, 4, 5],
    ),
    "a lone uncited choice holds its third": (
        ["D0u", "D1", "D1", "D1", "D1u", "D2"],
        [1, 2, 3, 4, 0],
        [0, 1, 2, 3, 5],
    ),
    "cited replaces the uncited choice of its own third": (
        ["D0", "D1", "D2u", "D2", "D0u", "D1u"],
        [0, 1, 4, 5, 2],
        [0, 1, 3, 4, 5],
    ),
    "RESULTS changes first": (
        ["P0", "P0", "M0", "M0", "R0", "R0", "P1", "M1", "R1"],
        [0, 1, 2, 3, 4, 5],
        [0, 1, 2, 3, 4, 8],
    ),
    "METHOD changes before PURPOSE": (
        ["P0", "P0", "M0", "M0", "R0", "R0", "P1", "M1"],
        [0, 1, 2, 3, 4, 5],
        [0, 1, 2, 4, 5, 7],
    ),
    "PURPOSE changes last": (
        ["P0", "P0", "M0", "M0", "R0", "R0", "P1"],
        [0, 1, 2, 3, 4, 5],
        [0, 2, 3, 4, 5, 6],
    ),
    "a point joins where every choice is needed": (["P0", "P1", "M1", "R1", "R2"], [0], [0, 3, 4]),
    "an empty section is filled before PURPOSE changes": (
        ["P0", "P0", "P1", "R1"],
        [0, 1],
        [0, 1, 3],
    ),
}


@pytest.mark.parametrize(("spots", "picks", "kept"), _SPREADS.values(), ids=_SPREADS.keys())
def test_spread_exchanges_only_what_a_third_needs(
    spots: list[str], picks: list[int], kept: list[int]
) -> None:
    """Which choice leaves, which point comes, and when nothing does.

    Mutation caught: a cited point given up for an uncited one, a third emptied
    to fill another, a section order that rewrites PURPOSE first.
    """
    pool, req = _spots(spots)
    assert sorted(_kept(pool, _consolidated(pool, req, picks))) == kept
    assert req.spread == len(set(kept) - set(picks))


def _some_spots(letters: str) -> st.SearchStrategy[list[str]]:
    """Pools of up to 16 points of the sections ``letters``, in document order, some uncited."""
    spot = st.builds(
        "{}{}{}".format,
        st.sampled_from("012"),
        st.sampled_from(letters),
        st.sampled_from(["", "u"]),
    )
    drawn = st.lists(spot, min_size=1, max_size=16)
    return drawn.map(lambda spots: [s[1] + s[0] + s[2:] for s in sorted(spots, key=lambda s: s[0])])


@given(spots=st.one_of(_some_spots("D"), _some_spots("PMR")), data=st.data())
def test_spread_holds_over_many_pools(spots: list[str], data: st.DataObject) -> None:
    """Coverage, caps, pool order and the model's own choices, whatever the pool and the choice.

    Mutation caught: a duplicate or a point past the cap, a third with a cited
    candidate left out, a choice exchanged where the document was covered.
    """
    pool, req = _spots(spots)
    picks: list[int] = []
    for name in _SECTIONS.values():
        mine = [i for i in pool.selectable if pool.entries[i].section == name]
        most = req.point_count if name is None else SECTION_POINT_MAX
        if mine:
            choice = st.lists(
                st.sampled_from(mine), min_size=int(name is None), max_size=most, unique=True
            )
            picks += data.draw(choice)
    if spots[0].startswith("D"):  # what the top-up adds is no choice of the model's
        picks += pool.pick(None, req.point_count - len(picks), picks)
    result = _consolidated(pool, req, picks)
    kept = _kept(pool, result)
    _check_chosen_from_pool(result, pool)
    assert len(set(kept)) == len(kept)
    assert len(result.points) <= req.point_count
    for points in [result.points, *(result.sections or {}).values()]:
        own = [i for i in kept if any(pool.entries[i].point is point for point in points)]
        assert own == sorted(own)
    assert all(len(points) <= 3 for points in (result.sections or {}).values())

    def reached(indices: Sequence[int]) -> set[str]:
        return {spots[i][1] for i in indices if not spots[i].endswith("u")}

    assert reached(kept) == reached(pool.selectable)
    missing = len(reached(pool.selectable) - reached(picks))
    assert len(set(kept) - set(picks)) == req.spread == missing


def _thirds(result: StructuredSummary, text: str) -> set[int]:
    """The thirds of ``text`` that ``result``'s citations start in."""
    spans = [point.citation for point in _result_points(result)]
    return {3 * span.start // len(text) for span in spans if span is not None}


def test_a_choice_from_the_first_parts_is_spread(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A selection taken wholly from the first parts ends up reaching the whole document.

    One that already covers it comes back as the model made it.

    Mutation caught: returning the model's choice as it stands, or judging a
    third by anything but where the citation starts.
    """
    caplog.set_level(logging.INFO, logger="DocSummarizer")
    text = long_document()
    early = {"PURPOSE": [0, 3, 6], "METHOD": [1, 4, 7], "RESULTS": [2, 5, 8]}
    reply = json.dumps({"sections": early, "conclusions": ["C."]})
    result, pool, _ = _pooled_run(monkeypatch, SUMMARY_TYPE_STRUCTURED, reply, text, 4096)
    assert result.sections is not None
    parts = {name: [_part_of(p) for p in result.sections[name]] for name in early}
    _LOG.info("k %s; parts per section: %s", result.parts_total, parts)
    assert parts["PURPOSE"] == parts["METHOD"] == [0, 1, 2]
    assert parts["RESULTS"][0] == 0
    assert _thirds(result, text) == {0, 1, 2}
    assert _pipeline_line(caplog.records)["spread"] == "2"

    caplog.clear()
    last = len(pool.selectable) - 3
    middle = 3 * (result.parts_total // 2)
    covering = {"PURPOSE": [0, 3], "METHOD": [1, middle + 1], "RESULTS": [last + 2]}
    reply = json.dumps({"sections": covering, "conclusions": ["C."]})
    result, pool, _ = _pooled_run(monkeypatch, SUMMARY_TYPE_STRUCTURED, reply, text, 4096)
    assert _kept(pool, result) == [pool.selectable[i] for ids in covering.values() for i in ids]
    assert _pipeline_line(caplog.records)["spread"] == "0"

    # Thirds are of the caller's whole text: behind blank lines, this document
    # starts in the second, and part 10 of 21 is the first in the last.
    text = "\n" * (3 * len(text) // 5) + text
    reply = json.dumps({"sections": early, "conclusions": ["C."]})
    result, _, _ = _pooled_run(monkeypatch, SUMMARY_TYPE_STRUCTURED, reply, text, 4096)
    assert result.sections is not None
    assert [_part_of(p) for p in result.sections["RESULTS"]] == [0, 1, 10]
    assert _thirds(result, text) == {1, 2}


def _placed(places: Mapping[int, Sequence[int]], select: Sequence[int]) -> Respond:
    """Detailed map answers quoting each part's sentences at ``places``; consolidation's ``select``.

    A part's point reads ``Part <part> at <place>.``. Place 99 quotes nothing,
    and a part missing from ``places`` has that one point.
    """

    def respond(index: int, messages: Sequence[Mapping[str, str]], _k: Mapping[str, object]) -> str:
        user = messages[-1]["content"]
        if POOL_MARK in user:
            return json.dumps({"lead": "Whole.", "select": select})
        body = _body(user)
        spans = split_sentences(body)
        points = [
            {
                "text": f"Part {index} at {place}.",
                "quote": "" if place == 99 else body[slice(*spans[place])],
            }
            for place in places.get(index, [99])
        ]
        return json.dumps({"lead": f"Part {index} lead.", "points": points})

    return respond


def test_two_parts_quoted_at_their_starts() -> None:
    """Two parts quoted at their starts leave the last third out: only the map could reach it.

    A late quote that the model left out comes in for its last choice.

    Mutation caught: a third counted from the part's index instead of the
    citation, or a spread that never ends on a third with no candidate.
    """
    text = document(595)  # halved at n_ctx 16384, N = 5
    for third, thirds in ((2, {0, 1}), (-1, {0, 1, 2})):
        llm = ScriptLLM(_placed({0: [0, 1, 2], 1: [0, 1, third]}, [0, 1, 2, 3, 4]))
        result = make_summarizer(llm, 16384).summarize_structured(text, SUMMARY_TYPE_DETAILED)
        chosen = [(_part_of(point), point.text.split()[-1]) for point in result.points]
        _LOG.info("part 1 quoted at 0, 1 and %s: %s", third, chosen)
        assert result.parts_total == 2
        last = "1." if third == 2 else "-1."
        assert chosen == [(0, "0."), (0, "1."), (0, "2."), (1, "0."), (1, last)]
        assert _thirds(result, text) == thirds


def test_an_uncited_point_stands_where_its_part_begins() -> None:
    """An uncited choice from the last part holds the last third; the one from part 0 leaves.

    Mutation caught: every uncited point placed at the document's start, or at
    its part's place in the text without the blank lines before it.
    """
    body = long_document()
    text = "\n" * (len(body) // 4) + body
    # Pool ids: part 0 has 0-2, then one per part; 2, 4, 5 and 6 are uncited.
    respond = _placed({0: [0, 1, 99], 1: [0]}, [0, 1, 4, 2, 6])
    result = make_summarizer(ScriptLLM(respond), 4096).summarize_structured(
        text, SUMMARY_TYPE_DETAILED
    )
    chosen = [point.text for point in result.points]
    _LOG.info("k %s: %s", result.parts_total, chosen)
    assert result.parts_total == 5
    spots = ("0 at 0", "0 at 1", "1 at 0", "2 at 99", "4 at 99")
    assert chosen == [f"Part {spot}." for spot in spots]


def test_groups_keep_a_point_of_every_third() -> None:
    """The last level's pool still offers every third when each group picks only its first part.

    Mutation caught: spreading the final choice alone, over a pool whose groups
    already dropped a third.
    """
    text = document(_GROUPED_SENTENCES)

    def respond(index: int, messages: Sequence[Mapping[str, str]], _k: Mapping[str, object]) -> str:
        user = messages[-1]["content"]
        if POOL_MARK in user:
            sections = {"PURPOSE": [0], "METHOD": [1], "RESULTS": [2]}
            return json.dumps({"sections": sections, "conclusions": ["C."]})
        reply = _tagged(index, user, SUMMARY_TYPE_STRUCTURED)
        return re.sub(r"point \d\.", lambda m: padded(m[0], _GROUPED_POINT_TOKENS), reply)

    llm = ScriptLLM(respond)
    result = make_summarizer(llm, 4096).summarize_structured(text, SUMMARY_TYPE_STRUCTURED)
    pools = [
        sorted({int(found[1]) for found in re.finditer(r"\] \w+: Part (\d+)", call.user)})
        for call in llm.calls
        if POOL_MARK in call.user
    ]
    _LOG.info("k %s; parts per consolidation pool: %s", result.parts_total, pools)
    # The middle third starts in part 4: the first group's part 0 alone would lose it.
    assert pools == [[0, 1, 2, 3, 4, 5, 6], [7, 8, 9, 10], [0, 4, 7]]
    assert _thirds(result, text) == {0, 1, 2}


def test_one_part_can_fill_a_section() -> None:
    """One part holding every RESULTS sentence fills RESULTS with its 3 cited points.

    Mutation caught: cutting the map's per-section count along with the
    conclusions count (``MAP_SECTION_POINTS = 2``): a map part could then never fill a section.
    """
    first = document(150)
    results = " ".join(f"Result {i}: the mill measured {i} tons of flour." for i in range(150))
    text = f"{first} {results}"

    def respond(
        _index: int, messages: Sequence[Mapping[str, str]], _k: Mapping[str, object]
    ) -> str:
        user = messages[-1]["content"]
        if POOL_MARK in user:
            return JUNK_REPLY
        body = _body(user)
        quotes = [body[s:e] for s, e in split_sentences(body)[:3]]
        if not quotes[0].startswith("Result"):
            point = {"text": "It records the mill.", "quote": quotes[0]}
            return json.dumps({"sections": {"PURPOSE": [point], "CONCLUSIONS": []}})
        points = [{"text": f"Result point {j}.", "quote": q} for j, q in enumerate(quotes)]
        return json.dumps({"sections": {"RESULTS": points, "CONCLUSIONS": []}})

    llm = ScriptLLM(respond)
    result = make_summarizer(llm, 8192).summarize_structured(text, SUMMARY_TYPE_STRUCTURED)
    assert result.sections is not None
    per_section = {name: [p.text for p in points] for name, points in result.sections.items()}
    _LOG.info("k %s; points per section: %s", result.parts_total, per_section)
    assert result.parts_total == 2
    got = result.sections["RESULTS"]
    assert [p.text for p in got] == [f"Result point {j}." for j in range(3)]
    assert all(p.citation is not None and p.citation.quote.startswith("Result") for p in got)


# Failed parts, the multi-part fallback and the hierarchy (§9.7.3, §9.7.6, §9.7.8).
_FOUR_PARTS = 280  # document(280): 4 Detailed parts at n_ctx 4096
_FOUR_STRUCTURED_PARTS = 70  # document(70): 4 Structured parts at n_ctx 4096
_FORTY_BRIEF_PARTS = 3650  # document(3650): 40 Brief parts at n_ctx 4096
_FORTY_DETAILED_PARTS = 3125  # document(3125): 40 Detailed parts at n_ctx 4096
_DOCUMENT_WORDS = "sacks of barley"  # in every sentence of the document, in no reply


def _failing_maps(failing: Mapping[int, str]) -> Respond:
    """Map part i answers by ``failing[i]`` (``parse``, ``error``) or usably; PP names its part."""
    maps: list[int] = []

    def respond(index: int, messages: Sequence[Mapping[str, str]], kw: Mapping[str, object]) -> str:
        if "response_format" not in kw:
            return f"Partial {len(maps) - 1} prose."
        if POOL_MARK in messages[-1]["content"]:
            return DETAILED_CT_REPLY
        maps.append(index)
        how = failing.get(len(maps) - 1)
        if how == "error":
            raise RuntimeError(ERROR_MARKER)
        return JUNK_REPLY if how == "parse" else DETAILED_REPLY

    return respond


def test_failed_parts_are_counted_and_never_remapped() -> None:
    """Each unusable part gets one prose partial and is counted; the document is read once.

    Mutation caught: skipping failed parts silently, or re-mapping the
    document after every part failed.
    """
    text = document(_FOUR_PARTS)
    llm = ScriptLLM(_failing_maps({1: "parse", 3: "error"}))
    result = make_summarizer(llm, 4096).summarize_structured(text, SUMMARY_TYPE_DETAILED)
    found = steps(llm.calls, SUMMARY_TYPE_DETAILED, result.parts_total)
    _LOG.info("parts 1 and 3 unusable: %s", found)
    assert result.parts_total == 4
    assert found == ["JM", "JM", "PP", "JM", "JM", "PP", "CT"]
    maps = [_body(call.user) for call, step in zip(llm.calls, found, strict=True) if step == "JM"]
    partials = [
        _body(call.user) for call, step in zip(llm.calls, found, strict=True) if step == "PP"
    ]
    assert partials == [maps[1], maps[3]]
    assert (result.parts_failed, result.degraded) == (2, False)
    pool = llm.calls[-1].user.split(POOL_MARK, 1)[1]
    assert "context: Partial 1 prose." in pool
    assert "context: Partial 3 prose." in pool

    llm = ScriptLLM(_failing_maps({0: "parse", 1: "error", 2: "parse", 3: "error"}))
    result = make_summarizer(llm, 4096).summarize_structured(text, SUMMARY_TYPE_DETAILED)
    found = steps(llm.calls, SUMMARY_TYPE_DETAILED, result.parts_total)
    _LOG.info("every part unusable: %s", found)
    assert found == ["JM", "PP"] * 4 + ["FS"]
    assert (result.parts_failed, result.degraded_reason) == (4, "all_parts")
    assert all(f"Partial {i} prose." in llm.calls[-1].user for i in range(4))
    rereads = [s for call, s in zip(llm.calls, found, strict=True) if _DOCUMENT_WORDS in call.user]
    assert rereads == ["JM", "PP"] * 4

    # A raising partial is a second failure: it propagates, and nothing runs after it.
    def fail_prose(
        _index: int, _messages: Sequence[Mapping[str, str]], kw: Mapping[str, object]
    ) -> str:
        if "response_format" not in kw:
            raise RuntimeError(ERROR_MARKER)
        return JUNK_REPLY

    llm = ScriptLLM(fail_prose)
    with pytest.raises(RuntimeError, match="error message"):
        _ = make_summarizer(llm, 4096).summarize_structured(text, SUMMARY_TYPE_DETAILED)
    assert steps(llm.calls, SUMMARY_TYPE_DETAILED, 4) == ["JM", "PP"]

    for reason, respond in _UNUSABLE:
        llm = ScriptLLM(respond)
        result = make_summarizer(llm, 4096).summarize_structured(
            short_document(), SUMMARY_TYPE_DETAILED
        )
        assert steps(llm.calls, SUMMARY_TYPE_DETAILED, 1) == ["J1", "F1"], reason
        assert result.degraded_reason == reason


def test_cancel_after_the_last_partial_starts_no_synthesis() -> None:
    """Stop during the fourth partial of a four-part run whose every part failed starts no FS.

    Mutation caught: the synthesis over the partials skipping the cancel check.
    """
    flag: list[bool] = []
    prose: list[int] = []

    def respond(index: int, messages: Sequence[Mapping[str, str]], kw: Mapping[str, object]) -> str:
        if "response_format" not in kw:
            prose.append(index)
            if len(prose) == 4:
                flag.append(True)
        return answer(JUNK_REPLY)(index, messages, kw)

    llm = ScriptLLM(respond)
    with pytest.raises(SummarizationCancelledError) as caught:
        _ = make_summarizer(llm, 4096).summarize_structured(
            document(_FOUR_STRUCTURED_PARTS),
            SUMMARY_TYPE_STRUCTURED,
            should_cancel=lambda: bool(flag),
        )
    stopped = caught.value.result
    found = steps(llm.calls, SUMMARY_TYPE_STRUCTURED, 4)
    _LOG.info("stopped after %s; result %s", found, stopped)
    assert isinstance(stopped, CancelledRun)
    assert found == ["JM", "PP"] * 4
    assert (stopped.parts_total, stopped.parts_failed) == (4, 4)


def _halvings(count: int) -> int:
    """Calls of the levels that halve ``count`` partials (rounded up) down to one."""
    total = 0
    while count > 1:
        count = math.ceil(count / 2)
        total += count
    return total


_LEVEL = re.compile(
    r"(reduce|consolidation) level (\d+): (\d+) (?:partials in (\d+) groups|groups)"
)


def _levels(caplog: pytest.LogCaptureFixture) -> list[tuple[int, ...]]:
    """Each logged level as (level, inputs, groups), inputs ``-1`` where the log names none."""
    levels: list[tuple[int, ...]] = []
    for record in caplog.records:
        match = _LEVEL.match(record.getMessage())
        if match is None:
            continue
        if match[4] is None:
            levels.append((int(match[2]), -1, int(match[3])))
        else:
            levels.append((int(match[2]), int(match[3]), int(match[4])))
    return levels


def _fits(llm: ScriptLLM, n_ctx: int) -> bool:
    return all(
        call.prompt_tokens + cast("int", call.kwargs["max_tokens"]) <= n_ctx for call in llm.calls
    )


def test_recursion_and_hierarchy_end(caplog: pytest.LogCaptureFixture) -> None:
    """Reduce levels and consolidation levels end within the bound the budgets give.

    Every reduce group holds at least two partials, so a level at most halves
    its count; a consolidation level that does not shrink the pool ends the run
    with the deterministic pick.

    Mutation caught: a reduce level that keeps the count (a group of one), or
    a hierarchy that loops when a level cannot shrink.
    """
    caplog.set_level(logging.INFO, logger="DocSummarizer")
    runs = (
        ("brief", SUMMARY_TYPE_BRIEF, _FORTY_BRIEF_PARTS, ("BR",)),
        ("fallback", SUMMARY_TYPE_DETAILED, _FORTY_DETAILED_PARTS, ("FR", "FS")),
    )
    for label, summary_type, sentences, reduce_steps in runs:
        caplog.clear()
        llm = ScriptLLM(maximal(JUNK_REPLY))
        result = make_summarizer(llm, 4096).summarize_structured(document(sentences), summary_type)
        k = result.parts_total
        reduces = [s for s in steps(llm.calls, summary_type, k) if s in reduce_steps]
        levels = _levels(caplog)
        _LOG.info(
            "%s over %s maximal partials: levels %s, %s reduce calls",
            label,
            k,
            levels,
            len(reduces),
        )
        assert k == 40
        assert _fits(llm, 4096), label
        assert len(levels) >= 2, label
        for _level, inputs, groups in levels:
            assert groups <= math.ceil(inputs / 2), label
        assert len(reduces) == sum(groups for _, _, groups in levels) + 1, label
        assert len(reduces) <= _halvings(k) + 1, label

    by_label = {path.label: path for path in PATHS}
    for label in ("detailed-levels-k", "detailed-no-shrink-k"):
        caplog.clear()
        path = by_label[label]
        llm = ScriptLLM(path.respond)
        result = make_summarizer(llm, 4096).summarize_structured(path.document(), path.summary_type)
        k = result.parts_total
        shrank = label == "detailed-levels-k"
        found = steps(llm.calls, path.summary_type, k, ends_on_ct=shrank)
        levels = _levels(caplog)
        _LOG.info("%s: %s parts, levels (level, -, groups) %s", label, k, levels)
        assert _fits(llm, 4096), label
        units = k
        for _level, _inputs, groups in levels:
            assert groups <= units, label
            units = groups
        assert found == ["JM"] * k + ["CG"] * sum(g for _, _, g in levels) + ["CT"] * shrank
        if shrank:
            assert len(levels) >= 2
            assert [g for _, _, g in levels] == sorted((g for _, _, g in levels), reverse=True)
            continue
        assert len(levels) == 1
        assert levels[0][2] == k
        stuck = [r.getMessage() for r in caplog.records if "did not shrink" in r.getMessage()]
        assert stuck == ["consolidation level 1 did not shrink; consolidation=deterministic"]
        assert len(result.points) == detailed_point_count(_token_count(path.document().strip()))


# R4's language legs over consolidation, the hierarchy, the fallbacks and a stop.
_JSON_FIELDS = {
    ("J1", SUMMARY_TYPE_DETAILED): '"lead" and every "text"',
    ("JM", SUMMARY_TYPE_DETAILED): '"lead" and every "text"',
    ("J1", SUMMARY_TYPE_STRUCTURED): 'every "text"',
    ("JM", SUMMARY_TYPE_STRUCTURED): 'every "text"',
    ("CG", SUMMARY_TYPE_DETAILED): '"lead"',
    ("CT", SUMMARY_TYPE_DETAILED): '"lead"',
    ("CG", SUMMARY_TYPE_STRUCTURED): 'every "conclusions" entry',
    ("CT", SUMMARY_TYPE_STRUCTURED): 'every "conclusions" entry',
}
_LANGUAGE_PATHS = (
    "detailed-consolidated-k",
    "structured-consolidated-k",
    "detailed-levels-k",
    "detailed-1-unusable",
    "structured-1-empty-unusable",
    "detailed-all-unusable-k",
    "structured-all-unusable-fr-k",
)
# (requested, what detection returns, the resolved language).
_LANGUAGE_CASES: tuple[tuple[str, str | None, str], ...] = (
    ("auto", None, "auto"),
    ("auto", "French", "French"),
    ("German", None, "German"),
    ("  Swahili ", None, "Swahili"),
)


def _structured_levels() -> PipelinePath:
    """A Structured run whose pool needs group levels."""
    return PipelinePath(
        "structured-levels-k",
        SUMMARY_TYPE_STRUCTURED,
        lambda: document(400),
        consolidate(long_points(SUMMARY_TYPE_STRUCTURED, LEVELS_POINT_TOKENS), STRUCTURED_CT_REPLY),
    )


def _expected_directive(step: str, summary_type: str, language: str) -> str:
    if step not in JSON_STEPS:
        if language == "auto":
            return _AUTO_LANGUAGE_DIRECTIVE
        return (
            f"Write the summary in {language}, "
            "even when the document is written in another language."
        )
    if language == "auto":
        return f"{_AUTO_LANGUAGE_DIRECTIVE} {_QUOTE_CLAUSE}"
    return f"{_QUOTE_CLAUSE} Write {_JSON_FIELDS[step, summary_type]} in {language}."


def _check_language(llm: ScriptLLM, path: PipelinePath, k: int, language: str) -> list[str]:
    """Every call states ``language`` in both turns, in its step's form; returns the steps."""
    found = steps(llm.calls, path.summary_type, k)
    for call, step in zip(llm.calls, found, strict=True):
        where = (path.label, language, step)
        directive = _expected_directive(step, path.summary_type, language)
        system, user = call.messages[0]["content"], call.user
        assert system.endswith(f" {directive}"), where
        assert user.endswith(f"\n\n{directive}"), where
        quoted = _QUOTE_CLAUSE in system and _QUOTE_CLAUSE in user
        assert quoted is (step in JSON_STEPS), where
    return found


def _stopped_language(path: PipelinePath, requested: str) -> str:
    """The language a run of ``path`` reports when stopped during its first consolidation."""
    flag: list[bool] = []

    def respond(index: int, messages: Sequence[Mapping[str, str]], kw: Mapping[str, object]) -> str:
        if POOL_MARK in messages[-1]["content"]:
            flag.append(True)
        return path.respond(index, messages, kw)

    with pytest.raises(SummarizationCancelledError) as caught:
        _ = make_summarizer(ScriptLLM(respond), 4096).summarize_structured(
            path.document(),
            path.summary_type,
            language=requested,
            should_cancel=lambda: bool(flag),
        )
    stopped = caught.value.result
    assert isinstance(stopped, CancelledRun)
    return stopped.language


def test_language_on_pipeline_legs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Consolidation, group levels, both fallbacks and a stop all carry the request's language.

    Mutation caught: a consolidation, group or fallback step that drops the
    language, names the wrong fields, or detects the language again.
    """
    detected: list[str | None] = []
    calls: list[str] = []

    def detect(text: str) -> str | None:
        calls.append(text)
        return detected[0]

    monkeypatch.setattr(language_module, "detect_language", detect)
    by_label = {path.label: path for path in PATHS}
    runs = [by_label[label] for label in _LANGUAGE_PATHS] + [_structured_levels()]
    seen: dict[str, int] = {}
    for requested, found_language, language in _LANGUAGE_CASES:
        detected[:] = [found_language]
        for path in runs:
            calls.clear()
            llm = ScriptLLM(path.respond)
            result = make_summarizer(llm, 4096).summarize_structured(
                path.document(), path.summary_type, language=requested
            )
            assert result.language == language, (path.label, language)
            assert len(calls) == (1 if requested == "auto" else 0), (path.label, language)
            for step in _check_language(llm, path, result.parts_total, language):
                seen[step] = seen.get(step, 0) + 1

        # A stop during the first group consolidation still carries the language.
        assert _stopped_language(by_label["detailed-levels-k"], requested) == language
    _LOG.info("completions checked per step: %s", seen)
    assert {"CT", "CG", "F1", "PP", "FR", "FS", "JM", "J1"} <= set(seen)


# §9.9.1's result fields, §4.5's cut_short, §9.11's progress and logs.
_DEGRADED: dict[str, str] = {
    "detailed-1-unusable": "parse",
    "structured-1-empty-unusable": "empty",
    "detailed-1-error-unusable": "error",
    "detailed-all-unusable-k": "all_parts",
    "structured-all-unusable-fr-k": "all_parts",
}
_PROSE_RESULT_STEPS = frozenset({"B1", "BR", "F1", "FS"})
_NO_CT = "detailed-no-shrink-k"  # its hierarchy ends on a level that did not shrink


def _path_steps(path: PipelinePath, llm: ScriptLLM, k: int) -> list[str]:
    return steps(llm.calls, path.summary_type, k, ends_on_ct=path.label != _NO_CT)


def _cut_at(path: PipelinePath, cut: int, *, streamed: bool = False) -> StructuredSummary:
    """``path`` run with call ``cut`` (0-based) ending on ``"length"``, every other on stop."""
    llm = ScriptLLM(path.respond, lambda index: "length" if index == cut else "stop")
    return make_summarizer(llm, 4096).summarize_structured(
        path.document(),
        path.summary_type,
        language="German",
        should_cancel=(lambda: False) if streamed else None,
    )


def test_result_fields_per_path() -> None:
    """Every path sets the result fields, and ``cut_short`` reads only the prose result's call.

    ``cut_short`` is True exactly when the call whose text is the result's
    prose (B1, the last BR, F1, FS) ended on ``"length"``; a cut map, partial,
    JSON or consolidation call leaves it False.

    Mutation caught: reading ``finish_reason`` from any completion other than
    the one whose text is the result's prose.
    """
    checked: list[str] = []
    cut_short = 0
    for path in PATHS:
        llm = ScriptLLM(path.respond)
        result = make_summarizer(llm, 4096).summarize_structured(
            path.document(), path.summary_type, language="German"
        )
        k = result.parts_total
        found = _path_steps(path, llm, k)
        reason = _DEGRADED.get(path.label)
        maps = sum(1 for step in found if step in {"BM", "JM"})
        assert k == (maps if path.label.endswith("-k") else 1), path.label
        assert result.language == "German", path.label
        failed = _failures_before(path, llm.calls, k, len(found))
        assert result.parts_failed == failed, path.label
        assert result.degraded_reason == reason, path.label
        assert result.degraded is (reason is not None), path.label
        assert result.run_stats is not None, path.label
        assert result.run_stats.calls == len(llm.calls), path.label
        assert 0 <= result.parts_failed <= k, path.label
        all_failed = path.summary_type != SUMMARY_TYPE_BRIEF and result.parts_failed == k
        assert result.degraded is all_failed, path.label
        if result.degraded:
            assert (result.points, result.sections) == ([], None), path.label
        assert result.cut_short is False, path.label
        # The first call of each step, and the last call: the one a prose result's text is.
        firsts = {step: found.index(step) for step in found}
        for cut in sorted({*firsts.values(), len(found) - 1}):
            expected = cut == len(found) - 1 and found[cut] in _PROSE_RESULT_STEPS
            assert _cut_at(path, cut).cut_short is expected, (path.label, found[cut])
            cut_short += expected
        checked.append(f"{path.label}: {found[-1]}")
    _LOG.info("paths checked: %s; prose results cut: %s", checked, cut_short)
    assert len(checked) == len(PATHS)
    # B1, the last BR, F1 (three classes), FS (with and without FR levels).
    assert cut_short == 7


def test_cut_short_detected_through_entry_points(caplog: pytest.LogCaptureFixture) -> None:
    """A Brief whose displayed call is cut says so, blocking or streamed; other cuts never do.

    A cut map partial is logged once and leaves ``cut_short`` False, as does a
    cut JSON call. (A stopped run raises with a ``CancelledRun``, which has no
    ``cut_short``.)

    Mutation caught: ``cut_short`` never set, or set from a map partial's or a
    JSON call's finish reason.
    """
    caplog.set_level(logging.INFO, logger="DocSummarizer")
    brief = PipelinePath("brief-1", SUMMARY_TYPE_BRIEF, short_document, answer(JUNK_REPLY))
    seen: list[tuple[str | None, bool, bool]] = []
    for finish, expected in (("length", True), ("stop", False), (None, False)):
        for streamed in (False, True):
            llm = ScriptLLM(brief.respond, lambda _i, reason=finish: reason)
            result = make_summarizer(llm, 4096).summarize_structured(
                brief.document(),
                SUMMARY_TYPE_BRIEF,
                should_cancel=(lambda: False) if streamed else None,
            )
            assert llm.calls[0].stream is streamed
            assert result.cut_short is expected, (finish, streamed)
            seen.append((finish, streamed, result.cut_short))

    caplog.clear()
    brief_k = PipelinePath("brief-k", SUMMARY_TYPE_BRIEF, long_document, answer(JUNK_REPLY))
    assert _cut_at(brief_k, 0).cut_short is False
    cut = [r.getMessage() for r in caplog.records if "completion hit max_tokens" in r.getMessage()]
    assert cut == ["completion hit max_tokens (BM, 1024 tokens)"]

    detailed = PipelinePath(
        "detailed-1", SUMMARY_TYPE_DETAILED, short_document, answer(DETAILED_REPLY)
    )
    result = _cut_at(detailed, 0)
    assert (result.cut_short, result.degraded) == (False, False)
    _LOG.info("Brief finish reasons (finish, streamed, cut_short): %s; map cut: %s", seen, cut)
    assert len(seen) == 6


_STAGES = {
    "B1": "reading",
    "BM": "reading",
    "J1": "reading",
    "JM": "reading",
    "PP": "reading",
    "BR": "combining",
    "CG": "combining",
    "CT": "combining",
    "F1": "fallback",
    "FR": "fallback",
    "FS": "fallback",
}
_GROWS = frozenset({"PP", "CG", "F1", "FR", "BR"})


def _per_call(
    emitted: Sequence[SummaryProgress],
) -> list[tuple[SummaryProgress, list[SummaryProgress]]]:
    """Each pre-call emission with the ``writing`` emissions that follow it."""
    grouped: list[tuple[SummaryProgress, list[SummaryProgress]]] = []
    for progress in emitted:
        if progress.stage == "writing":
            assert grouped, "writing before any call"
            grouped[-1][1].append(progress)
        else:
            grouped.append((progress, []))
    return grouped


def _check_progress(
    path: PipelinePath, llm: ScriptLLM, result: StructuredSummary, emitted: list[SummaryProgress]
) -> None:
    k = result.parts_total
    found = _path_steps(path, llm, k)
    streamed = llm.calls[0].stream
    calls = len(llm.calls)
    grouped = _per_call(emitted)
    label = (path.label, streamed)
    # The deterministic pick that replaces a planned CT closes the count with one more emission.
    closing = grouped[calls:]
    grouped = grouped[:calls]
    no_writing: list[SummaryProgress] = []
    wanted_closing = [(SummaryProgress(_STAGES["CT"], calls, calls), no_writing)]
    assert closing == (wanted_closing if path.label == _NO_CT else []), label
    assert grouped[0][0].steps == (1 if k == 1 else k + 1), label
    previous = grouped[0][0].steps
    for j, ((before, writing), step) in enumerate(zip(grouped, found, strict=True)):
        assert before.stage == _STAGES[step], (label, j, step)
        assert before.step == j, (label, j)
        assert before.steps > before.step, (label, j)
        if before.steps != previous:
            assert before.steps > previous, (label, j)
            assert step in _GROWS, (label, j, step)
        previous = before.steps
        # A JSON call of fail_json raises before its first token.
        tokens_arrive = not (path.respond is fail_json and step in JSON_STEPS)
        wanted = (
            [SummaryProgress("writing", before.step, before.steps)]
            if streamed and before.stage == "reading" and tokens_arrive
            else []
        )
        assert writing == wanted, (label, j, step)
    extra_br = max(found.count("BR") - 1, 0)
    grown = sum(found.count(step) for step in ("PP", "CG", "F1", "FR")) + extra_br
    assert previous == grouped[0][0].steps + grown, label
    assert result.run_stats is not None
    assert result.run_stats.calls == calls, label
    assert emitted[-1].steps == calls, label


def test_progress_per_path() -> None:
    """One emission before each call, counting calls finished and planned, in its step's stage.

    ``steps`` starts at 1 (one part) or k + 1, grows only when a PP, CG, F1,
    FR or extra BR call is scheduled (FS takes CT's place), and ends at the
    calls the run made. A streamed reading call adds one ``writing`` emission
    at its first token.

    Mutation caught: an emission per step instead of per call, a plan that
    never grows (or grows at a planned call), a stage named by the path
    instead of the step, or a deterministic pick that leaves the CT it
    replaced counted as planned.
    """
    checked: list[str] = []
    for path in PATHS:
        for streamed in (False, True):
            emitted: list[SummaryProgress] = []
            llm = ScriptLLM(path.respond)
            result = make_summarizer(llm, 4096).summarize_structured(
                path.document(),
                path.summary_type,
                should_cancel=(lambda: False) if streamed else None,
                on_progress=emitted.append,
            )
            _check_progress(path, llm, result, emitted)
            checked.append(f"{path.label} streamed={streamed}: {emitted[-1].steps}")
    _LOG.info("paths checked (final steps): %s", checked)
    assert len(checked) == 2 * len(PATHS)


_PART_LINE = re.compile(r"part (\d+)/(\d+): structured output unusable \((.+)\)")
_CONSOLIDATION: dict[str, str] = {
    "detailed-k": "deterministic",  # consolidation answered with a map reply: nothing chosen
    "structured-k": "deterministic",
    "detailed-consolidated-k": "model",
    "structured-consolidated-k": "model",
    "detailed-part-failed-k": "model",
    "detailed-levels-k": "model",
    _NO_CT: "deterministic",
    "detailed-map-error-k": "model",
}
_SECRETS = (_DOCUMENT_WORDS, ERROR_MARKER, QUOTE)


def _result_points(result: StructuredSummary) -> list[SummaryPoint]:
    return [*result.points, *(p for ps in (result.sections or {}).values() for p in ps)]


def _pipeline_line(records: Sequence[logging.LogRecord]) -> dict[str, str]:
    lines = [r.getMessage() for r in records if r.getMessage().startswith("pipeline ")]
    assert len(lines) == 1, lines
    return dict(field.split("=", 1) for field in lines[0].split()[1:])


def _check_logs(
    path: PipelinePath, result: StructuredSummary, caplog: pytest.LogCaptureFixture
) -> int:
    """The part and request lines carry ``result``'s counts; returns the records checked."""
    records = caplog.records
    k = result.parts_total
    parts = [_PART_LINE.match(r.getMessage()) for r in records]
    named = [match for match in parts if match is not None]
    assert len(named) == result.parts_failed, path.label
    assert all(int(match[2]) == k for match in named), path.label
    line = _pipeline_line(records)
    points = _result_points(result)
    consolidation = _CONSOLIDATION.get(path.label, "none")
    assert line == {
        "type": path.summary_type,
        "parts": str(k),
        "parts_failed": str(result.parts_failed),
        "pool": line["pool"],
        "selectable": line["selectable"],
        "cited": str(sum(1 for point in points if point.citation is not None)),
        "consolidation": consolidation,
        "levels": str(len(_levels(caplog))),
        "degraded": result.degraded_reason or "none",
        "points": str(len(points)),
        "spread": line["spread"],
    }, path.label
    pool, selectable = int(line["pool"]), int(line["selectable"])
    assert (pool > 0) is (consolidation != "none"), path.label
    assert 0 <= selectable <= pool, path.label
    texts = [point.text for point in points]
    for record in records:
        message = record.getMessage()
        assert record.exc_info is None, (path.label, message)
        assert not any(text in message for text in texts), (path.label, message)
    assert not any(secret in caplog.text for secret in _SECRETS), path.label
    return len(records)


def test_logs_carry_counts_only(caplog: pytest.LogCaptureFixture) -> None:
    """Part and request lines carry counts; no record carries document text, a point or a quote.

    A failing call's exception message carries the document's text too: its
    record names the class and the exception's class, never the message or a
    traceback. The request line is written on every exit, a raise and a stop
    included.

    Mutation caught: a log line quoting the document, a point or a quote, an
    exception logged with its message or ``exc_info``, or a request line that
    a raise or a stop skips.
    """
    caplog.set_level(logging.DEBUG, logger="DocSummarizer")
    text = document(_FOUR_PARTS)
    map_error = PipelinePath(
        "detailed-map-error-k", SUMMARY_TYPE_DETAILED, lambda: text, _failing_maps({1: "error"})
    )
    checked = 0
    for path in [*PATHS, map_error]:
        caplog.clear()
        result = make_summarizer(ScriptLLM(path.respond), 4096).summarize_structured(
            path.document(), path.summary_type
        )
        checked += _check_logs(path, result, caplog)
    errors = [r.getMessage() for r in caplog.records if "RuntimeError" in r.getMessage()]
    assert errors == ["part 2/4: structured output unusable (error: RuntimeError)"]

    def fail_prose(_i: int, _m: Sequence[Mapping[str, str]], kw: Mapping[str, object]) -> str:
        if "response_format" not in kw:
            raise RuntimeError(ERROR_MARKER)
        return JUNK_REPLY

    caplog.clear()
    with pytest.raises(RuntimeError):
        _ = make_summarizer(ScriptLLM(fail_prose), 4096).summarize_structured(
            text, SUMMARY_TYPE_DETAILED
        )
    raised = _pipeline_line(caplog.records)
    assert (raised["parts"], raised["parts_failed"], raised["points"]) == ("4", "1", "0")
    assert not any(secret in caplog.text for secret in _SECRETS)
    assert all(record.exc_info is None for record in caplog.records)
    checked += len(caplog.records)

    caplog.clear()
    flag: list[bool] = []

    def stop_at_second(index: int, m: Sequence[Mapping[str, str]], kw: Mapping[str, object]) -> str:
        if index == 1:
            flag.append(True)
        return answer(DETAILED_REPLY)(index, m, kw)

    with pytest.raises(SummarizationCancelledError):
        _ = make_summarizer(ScriptLLM(stop_at_second), 4096).summarize_structured(
            text, SUMMARY_TYPE_DETAILED, should_cancel=lambda: bool(flag)
        )
    stopped = _pipeline_line(caplog.records)
    assert (stopped["parts"], stopped["points"], stopped["degraded"]) == ("4", "0", "none")
    assert not any(secret in caplog.text for secret in _SECRETS)
    checked += len(caplog.records)
    _LOG.info("log records checked: %s", checked)
    assert checked > 0


# §9.8.1's invariant over every point-producing path, and its one matcher.
_SLOPPY_QUOTE = "the river mill on north bank ground 0 sacks of barley"
_UNRELATED_QUOTE = "The harbour ferry crosses the channel without a keel."
_FED_QUOTES = (QUOTE, _SLOPPY_QUOTE, _UNRELATED_QUOTE)


def _quoted_points(reply: object) -> list[dict[str, object]]:
    """The point objects of a parsed map reply that carry a quote."""
    if not isinstance(reply, dict):
        return []
    fields = cast("dict[str, object]", reply)
    entries: list[object] = []
    points = fields.get("points")
    if isinstance(points, list):
        entries.extend(cast("list[object]", points))
    sections = fields.get("sections")
    if isinstance(sections, dict):
        for section in cast("dict[str, object]", sections).values():
            if isinstance(section, list):
                entries.extend(cast("list[object]", section))
    quoted = [cast("dict[str, object]", e) for e in entries if isinstance(e, dict)]
    return [point for point in quoted if "quote" in point]


def _mixed_quotes(respond: Respond, fed: dict[str, str]) -> Respond:
    """``respond`` with each JSON reply's quotes cycled verbatim, sloppy, unrelated.

    ``fed`` records the quote each point text was given.
    """

    def mixed(
        index: int, messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]
    ) -> str:
        reply = respond(index, messages, kwargs)
        if "response_format" not in kwargs:
            return reply
        try:
            parsed = cast("object", json.loads(reply))
        except json.JSONDecodeError:
            return reply
        for j, point in enumerate(_quoted_points(parsed)):
            quote = _FED_QUOTES[j % len(_FED_QUOTES)]
            assert fed.setdefault(str(point["text"]), quote) == quote
            point["quote"] = quote
        return json.dumps(parsed)

    return mixed


def test_every_citation_is_verified() -> None:
    """Every citation verifiably holds its point's quote and is the document's own text.

    Each path's JSON replies mix verbatim, sloppy and unrelated quotes; the
    document starts with whitespace the runner strips, so offsets must add it back.

    Mutation caught: a citation kept from an unverified sentence, or offsets
    into the stripped text instead of the caller's.
    """
    checked: dict[str, int] = dict.fromkeys(_FED_QUOTES, 0)
    uncited = 0
    for path in PATHS:
        fed: dict[str, str] = {}
        text = "\n  " + path.document()
        llm = ScriptLLM(_mixed_quotes(path.respond, fed))
        result = make_summarizer(llm, 4096).summarize_structured(text, path.summary_type)
        for point in _result_points(result):
            citation = point.citation
            if citation is None:
                uncited += 1
                continue
            # A long point's text is shortened in the result; its start names it.
            quotes = {q for fed_text, q in fed.items() if fed_text.startswith(point.text)}
            assert len(quotes) == 1, (path.label, point.text)
            quote = quotes.pop()
            assert quote != _UNRELATED_QUOTE, (path.label, point.text)
            assert is_verified_match(quote, citation.quote), (path.label, point.text)
            assert text[citation.start : citation.end] == citation.quote, path.label
            checked[quote] += 1
    _LOG.info("citations checked per fed quote: %s; uncited points: %s", checked, uncited)
    assert checked[QUOTE] > 0
    assert checked[_SLOPPY_QUOTE] > 0
    assert uncited > 0


def test_one_matcher() -> None:
    """Fuzzy matching lives only in provenance.py.

    Mutation caught: a second matcher under ``src/``, which could cite what
    the verified-match predicate rejects.
    """
    src = Path(__file__).resolve().parents[1] / "src"
    names = ("SequenceMatcher", "get_matching_blocks", "find_longest_match")
    files = sorted(src.rglob("*.py"))
    hits: dict[str, list[str]] = {}
    for file in files:
        found = [name for name in names if name in file.read_text(encoding="utf-8")]
        if found:
            hits[file.relative_to(src).as_posix()] = found
    _LOG.info("files scanned: %s; hits: %s", len(files), hits)
    assert files
    assert set(hits) == {"docsummarizer/provenance.py"}


def _silent(*steps_silent: str, first: int = 0) -> Respond:
    """A model with no text for ``steps_silent``, or, for BM, for its ``first`` parts."""

    def respond(index: int, messages: Sequence[Mapping[str, str]], kw: Mapping[str, object]) -> str:
        user = messages[-1]["content"]
        if "response_format" in kw:
            step = "JSON"
        else:
            step = "reduce" if "Section summaries:" in user else "read"
        if step in steps_silent or (step == "read" and index < first):
            return " \n"
        return answer(JUNK_REPLY)(index, messages, kw)

    return respond


def test_a_brief_part_with_no_text_is_counted_and_left_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The result says how many parts are missing, and the last call never sees an empty one.

    Mutation caught: a Brief that always reports 0 failed parts, or an empty
    partial handed to the reduce.
    """
    caplog.set_level(logging.INFO, logger="DocSummarizer")
    llm = ScriptLLM(_silent(first=2))
    result = make_summarizer(llm, 4096).summarize_structured(long_document(), SUMMARY_TYPE_BRIEF)
    k = result.parts_total
    assert k > 3
    assert (result.parts_failed, result.degraded, result.cut_short) == (2, False, False)
    partials = llm.calls[-1].user.split("Section summaries:\n", 1)[1]
    assert partials.startswith("Prose summary 2.\n\nProse summary 3.")
    named = [message for message in caplog.messages if "the answer was empty" in message]
    assert named == [f"part {i}/{k}: the answer was empty" for i in (1, 2)]
    assert _pipeline_line(caplog.records)["parts_failed"] == "2"


@pytest.mark.parametrize(
    ("summary_type", "text", "silent", "last"),
    [
        (SUMMARY_TYPE_BRIEF, short_document, ("read",), "B1"),
        (SUMMARY_TYPE_BRIEF, long_document, ("read",), "BM"),
        (SUMMARY_TYPE_BRIEF, long_document, ("reduce",), "BR"),
        (SUMMARY_TYPE_DETAILED, short_document, ("JSON", "read"), "F1"),
        (SUMMARY_TYPE_DETAILED, long_document, ("JSON", "read"), "PP"),
        (SUMMARY_TYPE_STRUCTURED, long_document, ("JSON", "reduce"), "FS"),
    ],
)
def test_a_model_that_says_nothing_fails_the_request(
    summary_type: str, text: Callable[[], str], silent: tuple[str, ...], last: str
) -> None:
    """Nothing back is an error with a reason, not an empty summary.

    Mutation caught: an empty text returned as a finished summary, or a last
    call that is asked to summarize no partials and can only invent.
    """
    llm = ScriptLLM(_silent(*silent))
    with pytest.raises(RuntimeError, match=r"^The model returned no text\. Try again"):
        _ = make_summarizer(llm, 4096).summarize_structured(text(), summary_type)
    k = 1 if text is short_document else 2
    assert classify(llm.calls[-1], summary_type, k) == last


def test_stop_is_seen_between_the_quotes_of_an_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Stop during a slow search ends the run before the next quote, not after the last.

    Mutation caught: Stop looked at only before a model call.
    """
    searched: list[str] = []

    def search(quote: str, _text: str, _sentences: object) -> None:
        searched.append(quote)

    monkeypatch.setattr(model_manager, "locate_quote", search)
    llm = ScriptLLM(answer(DETAILED_REPLY))
    with pytest.raises(SummarizationCancelledError) as caught:
        _ = make_summarizer(llm, 4096).summarize_structured(
            long_document(), SUMMARY_TYPE_DETAILED, should_cancel=lambda: bool(searched)
        )
    assert len(searched) == 1
    assert len(llm.calls) == 1
    assert caught.value.result is not None
