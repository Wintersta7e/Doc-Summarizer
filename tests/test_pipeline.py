# SPDX-License-Identifier: MIT
"""The summary pipeline's contract, against a scripted model (no llama-cpp)."""

from __future__ import annotations

import ast
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from docsummarizer import model_manager
from docsummarizer.model_manager import (
    SUMMARY_TYPE_BRIEF,
    SUMMARY_TYPE_DETAILED,
    SUMMARY_TYPE_STRUCTURED,
    CancelledRun,
    SummarizationCancelledError,
    Summarizer,
    _Request,
)
from tests.pipeline_fakes import (
    DETAILED_REPLY,
    JSON_STEPS,
    JSON_SYSTEM_MARK,
    JUNK_REPLY,
    PATHS,
    ScriptLLM,
    answer,
    classify,
    document,
    long_document,
    make_summarizer,
    short_document,
    tokens,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from docsummarizer.model_manager import LanguageSource
    from tests.pipeline_fakes import Call, PipelinePath

_LOG = logging.getLogger(__name__)

# The spec's sampling per path, typed here so the test never reads the code's copy.
_PROSE = {"temperature": 0.3, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.0}
_JSON = {"temperature": 0.1, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.0}


def test_every_completion_passes_its_path_sampling_and_seed() -> None:
    """Every call states its path's five sampling values, its seed and its budget.

    Mutation caught: a completion relying on llama-cpp-python's default for any
    of the five values, or omitting ``seed``.
    """
    per_path = {"prose": 0, "json": 0}
    for path in PATHS:
        llm = ScriptLLM(path.respond)
        result = make_summarizer(llm, 4096).summarize_structured(path.document(), path.summary_type)
        if path.label.endswith("-k"):
            assert result.parts_total > 1, path.label
        for call in llm.calls:
            step = classify(call, result.summary_type, result.parts_total)
            kind = "json" if step in JSON_STEPS else "prose"
            expected = _JSON if kind == "json" else _PROSE
            sent = {key: call.kwargs.get(key) for key in expected}
            assert sent == expected, (path.label, step)
            assert isinstance(call.kwargs.get("seed"), int), (path.label, step)
            assert isinstance(call.kwargs.get("max_tokens"), int), (path.label, step)
            per_path[kind] += 1
    _LOG.info("completions checked per path: %s", per_path)
    assert per_path["prose"] > 0
    assert per_path["json"] > 0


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


def _failures_before(path: PipelinePath, calls: Sequence[Call], j: int) -> int:
    """JSON parts that failed before call ``j`` (1-based): the unusable path's JSON calls."""
    if not path.label.endswith("-unusable"):
        return 0
    return sum(1 for call in calls[: j - 1] if _is_json(call))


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
            assert stopped.parts_failed == _failures_before(path, reference.calls, j), label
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
# Until point counts scale with length, a Detailed single pass asks for 3 points.
_T_PROSE = {"B1": 1024, "BM": 1024, "BR": 1024, "PP": 512, "FR": 512, "F1": 1024, "FS": 1024}
_T_JSON = {
    ("J1", SUMMARY_TYPE_DETAILED): 256 * (3 + 1),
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


def _expected_max_tokens(step: str, summary_type: str, n_ctx: int) -> int:
    is_json = step in JSON_STEPS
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
            result = s.summarize_structured(path.document(), path.summary_type)
            for call in llm.calls:
                step = classify(call, result.summary_type, result.parts_total)
                max_tokens = call.kwargs["max_tokens"]
                assert isinstance(max_tokens, int)
                where = (n_ctx, path.label, step)
                assert max_tokens == _expected_max_tokens(step, result.summary_type, n_ctx), where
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


def test_parts_cut_at_the_map_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parts are cut at the map step's budget, and a document fitting one map part is halved.

    Mutation caught: a document longer than its single pass but within one map
    part run as one call, or cut at a headroom-shrunk half that leaves a small
    third part.
    """
    # A long document: as many parts as the map budget, less the cut headroom, needs.
    llm = ScriptLLM(answer(DETAILED_REPLY))
    s = make_summarizer(llm, 8192)
    text = document(1500)
    doc_tokens = _token_count(text)
    budget = s._input_budget("JM", SUMMARY_TYPE_DETAILED, 3)
    expected = math.ceil(doc_tokens / (budget * model_manager._CHUNK_HEADROOM))
    result = s.summarize_structured(text, SUMMARY_TYPE_DETAILED)
    parts = _document_parts(llm, "JM", SUMMARY_TYPE_DETAILED, result.parts_total)
    _LOG.info(
        "long: %s tokens, map budget %s, expected %s, k %s, parts %s",
        doc_tokens,
        budget,
        expected,
        len(parts),
        [_token_count(part) for part in parts],
    )
    assert len(parts) == result.parts_total == expected
    assert all(_token_count(part) <= budget for part in parts)

    # A single pass asking for more points leaves less input than one map part,
    # so a document between the two budgets is halved: exactly two map calls.
    monkeypatch.setattr(model_manager, "_DETAILED_POINT_COUNT", 7)
    llm = ScriptLLM(answer(DETAILED_REPLY))
    s = make_summarizer(llm, 8192)
    single = s._input_budget("J1", SUMMARY_TYPE_DETAILED, 7)
    budget = s._input_budget("JM", SUMMARY_TYPE_DETAILED, 7)
    text = document(240)
    doc_tokens = _token_count(text)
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
