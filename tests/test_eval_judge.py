# SPDX-License-Identifier: MIT
"""Tests for ``scripts/eval/judge.py`` and ``run.py --judge``: claims, evidence, verdicts.

Fixtures are short project-written texts about a lighthouse keeper, a village
bakery and a river ferry.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import socket
import sys
from fractions import Fraction
from typing import TYPE_CHECKING, NoReturn, Protocol, cast

import pytest
from typing_extensions import override

from docsummarizer import gguf, hardware, model_manager, native, non_thinking, provenance
from eval import judge, metrics, run
from tests.gguf_writer import write_model_gguf
from tests.test_eval_runner import (
    _CARD,
    _COMPARE_CASES,
    _app_load,
    _built,
    _compare_file,
    _compared,
    _corpus,
    _EvalLLM,
    _fake_llama,
    _GrammarStandIn,
    _machine,
    _one_case_argv,
    _shell,
    _WarmingLLM,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path
    from types import ModuleType

    from docsummarizer.hardware import ComputePlan
    from docsummarizer.model_manager import (
        CreateChatCompletionResponse,
        CreateChatCompletionStreamResponse,
    )
    from tests.test_eval_runner import _Respond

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


# --------------------------------------------------------------------------- #
# run.py --judge
# --------------------------------------------------------------------------- #

_DOC_ID = "en-lit-s"
_BUILD_EVENTS: list[tuple[str, ...]] = []


@pytest.fixture(autouse=True)
def _fresh_native() -> Iterator[None]:
    """Each test starts as a fresh process would: no library set selected yet."""
    native._reset_native_state()
    hardware._reset_process_state()
    run._NATIVE_RUN.selection = None
    _BUILD_EVENTS.clear()
    yield
    native._reset_native_state()
    hardware._reset_process_state()
    run._NATIVE_RUN.selection = None


class _JudgeLLM(_EvalLLM):
    """A judge stand-in that records its close and every completion's options."""

    def __init__(self, name: str, respond: _Respond) -> None:
        super().__init__(respond)
        self.name: str = name
        self.options: list[Mapping[str, object]] = []

    @override
    def create_chat_completion(
        self, *, messages: Sequence[Mapping[str, str]], stream: bool = False, **kwargs: object
    ) -> CreateChatCompletionResponse | Iterator[CreateChatCompletionStreamResponse]:
        self.options.append(kwargs)
        return super().create_chat_completion(messages=messages, stream=stream, **kwargs)

    def close(self) -> None:
        _BUILD_EVENTS.append(("close", self.name))


def _claim_of(messages: Sequence[Mapping[str, str]]) -> str:
    return messages[-1]["content"].rsplit("Claim: ", 1)[1].split("\n\n", 1)[0]


def _by_keyword(messages: Sequence[Mapping[str, str]], _kwargs: Mapping[str, object]) -> str:
    claim = _claim_of(messages)
    if "ferry" in claim:
        return "SUPPORTED"
    if "bakery" in claim:
        return "**UNSUPPORTED**"
    return "Maybe"


def _judges(monkeypatch: pytest.MonkeyPatch, respond: _Respond = _by_keyword) -> list[_JudgeLLM]:
    """Every build is a fresh judge fake; each build and close is recorded in order."""
    built: list[_JudgeLLM] = []
    _ = _fake_llama(monkeypatch)

    def build(build: run.ModelBuild, *, n_ctx: int | None = None) -> run.RunnerModel:
        _BUILD_EVENTS.append(("build", build.model.name, str(n_ctx)))
        fake = _JudgeLLM(build.model.name, respond)
        built.append(fake)
        return _built(_shell(fake, n_ctx or 0))

    monkeypatch.setattr(run, "build_summarizer", build)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return built


def _stored_run(tmp_path: Path) -> tuple[Path, Path]:
    """An eval dir holding one document, and a results file of three case runs on it."""
    eval_dir = _corpus(tmp_path / "eval", (_DOC_ID,))
    text = (eval_dir / "corpus" / f"{_DOC_ID}.txt").read_bytes()
    header: dict[str, object] = {
        "kind": "header",
        "documents": {_DOC_ID: {"sha256": hashlib.sha256(text).hexdigest()}},
    }
    detailed: dict[str, object] = {
        "lead": "The ferry leaves the pier at six.",
        "points": [_point("The ferry crosses the river.", 0), _point("A bakery sells bread.")],
        "sections": None,
        "text": "",
    }
    brief: dict[str, object] = {
        "lead": None,
        "points": [],
        "sections": None,
        "text": "Every morning the wooden pier sends off the ferry at six.",
    }
    lines: list[dict[str, object]] = [
        header,
        {"kind": "call", "run": 0, "content": "stored"},
        {
            "kind": "case_run",
            "run": 0,
            "case": f"{_DOC_ID}/detailed/auto",
            "seed": 0,
            "repetition": 0,
            "result": detailed,
        },
        {
            "kind": "case_run",
            "run": 1,
            "case": f"{_DOC_ID}/detailed/auto",
            "seed": 0,
            "repetition": 1,
            "result": detailed,
        },
        {
            "kind": "case_run",
            "run": 2,
            "case": f"{_DOC_ID}/brief/auto",
            "seed": 0,
            "repetition": 0,
            "result": brief,
        },
    ]
    source = eval_dir / "results" / "20261201T000000Z-smoke-0123456789ab.jsonl"
    source.parent.mkdir(parents=True)
    _ = source.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return eval_dir, source


def _judge_files(tmp_path: Path, eval_dir: Path, listed: int = 2) -> list[Path]:
    """Two judge files; the first ``listed`` are named in judges.json by their sha256."""
    models: list[Path] = []
    for name in ("g1.gguf", "g2.gguf"):
        model = tmp_path / name
        _ = model.write_bytes(f"GGUF stand-in {name}".encode())
        models.append(model)
    _list_judges(eval_dir, models[:listed])
    return models


def _list_judges(eval_dir: Path, models: Sequence[Path]) -> None:
    entries = [
        {
            "path": model.name,
            "sha256": hashlib.sha256(model.read_bytes()).hexdigest().upper(),
            "licence": "project",
            "family": f"family-{model.stem}",
        }
        for model in models
    ]
    (eval_dir / "judges").mkdir()
    _ = (eval_dir / "judges" / "judges.json").write_text(
        json.dumps({"judges": entries}), encoding="utf-8"
    )


def _judge(eval_dir: Path, source: Path, models: Sequence[Path], *flags: str) -> int:
    argv = ["--eval-dir", str(eval_dir), "--judge", source.name, *flags]
    for model in models:
        argv += ["--judge-model", str(model)]
    return run.main(argv)


def _judged(eval_dir: Path) -> list[dict[str, object]]:
    files = sorted((eval_dir / "results").glob("*-judge-*.jsonl"))
    assert len(files) == 1, files
    lines = files[0].read_text(encoding="utf-8").splitlines()
    return [cast("dict[str, object]", json.loads(line)) for line in lines]


def test_judge_runs_one_judge_at_a_time_and_writes_verdicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches both judges loaded before either closes: 11.5 GB would sit in memory at once."""

    def refuse(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("socket")

    built = _judges(monkeypatch)
    monkeypatch.setattr(socket, "socket", refuse)
    eval_dir, source = _stored_run(tmp_path)
    models = _judge_files(tmp_path, eval_dir)

    code = _judge(eval_dir, source, models)
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    _LOG.info("events: %s", _BUILD_EVENTS)
    assert code == 0
    window = str(judge.JUDGE_N_CTX)
    assert [
        ("build", "g1.gguf", window),
        ("close", "g1.gguf"),
        ("build", "g2.gguf", window),
        ("close", "g2.gguf"),
    ] == _BUILD_EVENTS
    options = [option for fake in built for option in fake.options]
    assert len(options) == 2 * 4
    assert {option["temperature"] for option in options} == {0.0}
    assert {option["max_tokens"] for option in options} == {judge.JUDGE_MAX_TOKENS}
    assert not any("response_format" in option for option in options)

    lines = _judged(eval_dir)
    stored = source.read_text(encoding="utf-8").splitlines()
    assert [json.dumps(line) for line in lines[1 : len(stored)]] == stored[1:]
    judged = cast("dict[str, object]", lines[0]["judged"])
    shas = [hashlib.sha256(model.read_bytes()).hexdigest() for model in models]
    on_cpu = {"backend": "cpu", "layers_on_gpu": 0, "layers_total": 0}
    assert judged["judges"] == [
        {"sha256": shas[0], "family": "family-g1", **on_cpu},
        {"sha256": shas[1], "family": "family-g2", **on_cpu},
    ]
    assert judged["prompt_hash"] == judge.judge_prompt_hash()
    assert judged["n_ctx"] == judge.JUDGE_N_CTX
    assert judged["grammar"] == judge.JUDGE_GRAMMAR
    assert {"commit", "dirty", "gated_hash"} <= set(judged)
    claims = [line for line in lines if line["kind"] == "claim"]
    assert [(line["run"], line["claim"], line["evidence"]) for line in claims] == [
        (0, 0, "windows"),
        (0, 1, "citation"),
        (0, 2, "windows"),
        (2, 0, "windows"),
    ]
    assert claims[1]["verdicts"] == dict.fromkeys(shas, "SUPPORTED")
    assert claims[2]["verdicts"] == dict.fromkeys(shas, "UNSUPPORTED")
    m9 = [line for line in lines if line["kind"] == "m9"]
    assert [(line["run"], line["judge"]) for line in m9] == [
        (0, shas[0]),
        (0, shas[1]),
        (2, shas[0]),
        (2, shas[1]),
    ]
    assert (m9[0]["supported"], m9[0]["judged"], m9[0]["unjudged"]) == (2, 3, 0)
    assert f"judge {shas[0][:12]} (family-g1): claims 4, judged 4" in out


def test_judge_refuses_an_unlisted_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _ = _judges(monkeypatch)
    eval_dir, source = _stored_run(tmp_path)
    models = _judge_files(tmp_path, eval_dir, listed=1)

    code = _judge(eval_dir, source, models)
    same = _judge(eval_dir, source, [models[0], models[0]])
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    assert (code, same) == (2, 2)
    assert "g2.gguf: its sha256 is not listed" in out
    assert "one or two distinct" in out
    assert _BUILD_EVENTS == []
    assert not list((eval_dir / "results").glob("*-judge-*"))


def test_judge_marks_over_window_claims_unjudged_and_never_resets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A claim over the window is counted, never sent; a context error counts the same."""
    over = judge.JUDGE_N_CTX
    counts = {"bakery": over}

    def count(_self: model_manager.Summarizer, text: str) -> int:
        return next((n for word, n in counts.items() if word in text), 10)

    def answer(messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]) -> str:
        if "pier" in _claim_of(messages):
            msg = f"Requested tokens ({over + 1}) exceed context window of {over}"
            raise ValueError(msg)
        return _by_keyword(messages, kwargs)

    built = _judges(monkeypatch, answer)
    monkeypatch.setattr(model_manager.Summarizer, "_count_tokens", count)
    eval_dir, source = _stored_run(tmp_path)
    models = _judge_files(tmp_path, eval_dir)

    code = _judge(eval_dir, source, models[:1])
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    assert code == 0
    assert [event for fake in built for event in fake.events if event == ("reset",)] == []
    claims = [line for line in _judged(eval_dir) if line["kind"] == "claim"]
    said = [next(iter(cast("dict[str, str]", line["verdicts"]).values())) for line in claims]
    _LOG.info("verdicts: %s", said)
    assert said.count("unjudged") == 3
    assert "SUPPORTED" in said
    m9 = [line for line in _judged(eval_dir) if line["kind"] == "m9"]
    assert sum(cast("int", line["unjudged"]) for line in m9) == 3
    assert "unjudged 3" in out


def test_judge_counts_an_answer_of_only_reasoning_as_unparsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A judge that thinks about one claim and never answers costs that claim, not the pass.

    Catches: the pipeline's refusal of a reasoning-only answer escaping the
    judge pass, and one counted as a verdict or as a claim that did not fit.
    """
    complete = model_manager.Summarizer._complete

    def thinking(
        self: model_manager.Summarizer,
        req: model_manager._Request,
        step: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
    ) -> model_manager._Completion:
        if "bakery" in _claim_of(messages):
            msg = "the completion held only reasoning"
            raise non_thinking.ThinkingOutputError(msg)
        return complete(self, req, step, messages, max_tokens=max_tokens)

    _ = _judges(monkeypatch)
    monkeypatch.setattr(model_manager.Summarizer, "_complete", thinking)
    eval_dir, source = _stored_run(tmp_path)
    models = _judge_files(tmp_path, eval_dir)

    code = _judge(eval_dir, source, models[:1])
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    assert code == 0
    lines = _judged(eval_dir)
    claims = [line for line in lines if line["kind"] == "claim"]
    said = [next(iter(cast("dict[str, str]", line["verdicts"]).values())) for line in claims]
    _LOG.info("verdicts: %s", said)
    assert said == ["SUPPORTED", "SUPPORTED", "unparsed", "SUPPORTED"]
    first = next(line for line in lines if line["kind"] == "m9")
    counts = [first[name] for name in ("supported", "judged", "unparsed", "unjudged")]
    assert counts == [2, 2, 1, 0]
    assert "claims 4, judged 3, unjudged 0, unparsed 1" in out


# --------------------------------------------------------------------------- #
# The judge's answer, held to its two words
# --------------------------------------------------------------------------- #


def test_only_the_judges_are_held_to_two_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every call of ``--judge`` and ``--calibrate`` carries the grammar; a summary's never does.

    Catches one mode left free to misspell its verdict, and the hold outliving
    the judges: the model under test would then answer SUPPORTED to a novel.
    """
    built = _judges(monkeypatch)
    eval_dir, source = _stored_run(tmp_path)
    models = _judge_files(tmp_path, eval_dir)
    labels = _label_file(eval_dir, [_label("The ferry sails at six.", _S, "written")])
    assert _judge(eval_dir, source, models) == 0
    assert _calibrate(eval_dir, labels, models) == 0
    held = [option.get("grammar") for fake in built for option in fake.options]
    texts = [one.text if isinstance(one, _GrammarStandIn) else one for one in held]
    # Two judges, four claims to judge and one row to calibrate on.
    assert texts == [judge.JUDGE_GRAMMAR] * 2 * (4 + 1)
    stored = eval_dir / "calibration" / "calibration.json"
    record = cast("dict[str, object]", json.loads(stored.read_text(encoding="utf-8")))
    assert record["grammar"] == judge.JUDGE_GRAMMAR

    summaries = _judges(monkeypatch, lambda _messages, _kwargs: "The ferry sails at six.")
    under_test = _corpus(tmp_path / "tier", ("zh-lit-m",))
    _ = run.main(_one_case_argv(under_test, models[0]))
    _LOG.info("%s", capsys.readouterr().out)
    options = [option for fake in summaries for option in fake.options]
    assert options
    assert not any("grammar" in option for option in options)


class _GrammarLibrary(Protocol):
    """What the real ``llama_cpp`` parses a grammar with; a null pointer is a refusal."""

    llama_sampler_init_grammar: Callable[[None, bytes, bytes], object]
    llama_sampler_free: Callable[[object], None]


class _RealGrammar(Protocol):
    """The two texts the real grammar object hands to the parser."""

    _grammar: str
    _root: str


def test_the_real_library_parses_the_judge_grammar() -> None:
    """The library builds the object without reading it, so its own parser is asked too.

    Catches a grammar the parser refuses, which a judge would only meet as a
    crash at its first claim. No model is loaded.
    """
    module = cast("ModuleType", pytest.importorskip("llama_cpp"))
    library = cast("_GrammarLibrary", cast("object", module))
    grammar = cast("_RealGrammar", run._grammar(module, judge.JUDGE_GRAMMAR))
    parsed: list[bool] = []
    for text in (grammar._grammar, "root ::= missing"):
        sampler = library.llama_sampler_init_grammar(None, text.encode(), grammar._root.encode())
        parsed.append(bool(sampler))
        if sampler:
            library.llama_sampler_free(sampler)
    assert grammar._grammar == judge.JUDGE_GRAMMAR
    assert parsed == [True, False]


# --------------------------------------------------------------------------- #
# Judges on the graphics card
# --------------------------------------------------------------------------- #

# What a load leaves free, and one micro-batch's fixed share of the buffers.
_CARD_BASE = 2**30 + 32 * 2**20


def _unrated_judges(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, eval_dir: Path, free: int, tokens: int = 16
) -> tuple[list[Path], list[tuple[ComputePlan, int]], _WarmingLLM]:
    """Two listed judges of an architecture the app does not rate, and a card with ``free`` bytes.

    Their headers are real files read by the app's reader; the second has ``tokens``
    tokens. The runner's own load site runs, up to the factory whose calls are returned.
    """
    fake = _WarmingLLM()
    fake.respond = _by_keyword
    calls = _app_load(monkeypatch, _machine(dataclasses.replace(_CARD, vram_free=free)), fake)
    monkeypatch.setattr(model_manager, "inspect_gguf", gguf.inspect_gguf)
    models = [
        write_model_gguf(tmp_path / f"{name}.gguf", architecture="glm4", name=name, n_tokens=size)
        for name, size in (("g1", 16), ("g2", tokens))
    ]
    _list_judges(eval_dir, models)
    return models, calls, fake


def test_unrated_judges_run_wholly_on_the_card_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--n-gpu-layers -1`` puts both judges on the card, and only the judges.

    Catches the judge's rating reaching the same file as the model under test,
    through the constant or through the header reader's memo, and a judged file
    that passes the judge's device off as the summary run's.
    """
    eval_dir, source = _stored_run(tmp_path)
    models, calls, _ = _unrated_judges(monkeypatch, tmp_path, eval_dir, _CARD.vram_free)
    labels = _label_file(eval_dir, [_label("The ferry sails at six.", _S, "written")])
    assert _calibrate(eval_dir, labels, models) == 0
    assert [(plan.device, plan.reason) for plan, _ in calls] == [(None, "model_unrated")] * 2

    record: dict[str, object] = {}
    for mode in ("judge", "calibrate"):
        calls.clear()
        if mode == "judge":
            assert _judge(eval_dir, source, models, "--n-gpu-layers", "-1") == 0
            header = _judged(eval_dir)[0]
            record = cast("dict[str, object]", header.pop("judged"))
            assert header == json.loads(source.read_text(encoding="utf-8").splitlines()[0])
        else:
            assert _calibrate(eval_dir, labels, models, "--n-gpu-layers", "-1") == 0
            stored = eval_dir / "calibration" / "calibration.json"
            record = cast("dict[str, object]", json.loads(stored.read_text(encoding="utf-8")))
        _LOG.info("%s: %s\n%s", mode, calls, record)
        placed = [(p.device, p.n_gpu_layers, p.layers_on_gpu, p.layers_total) for p, _ in calls]
        assert placed == [(_CARD, -1, 3, 3)] * 2
        assert [n_ctx for _, n_ctx in calls] == [judge.JUDGE_N_CTX] * 2
        for entry in cast("list[dict[str, object]]", record["judges"]):
            where = (entry["backend"], entry["layers_on_gpu"], entry["layers_total"])
            assert where == ("gpu:Test GPU A", 3, 3)
        assert record["native"] == run._native_header()

    calls.clear()
    _ = capsys.readouterr()
    under_test = _corpus(tmp_path / "tier", ("zh-lit-m",))
    for model in models:
        code = run.main(_one_case_argv(under_test, model, "--n-gpu-layers", "-1"))
        out = capsys.readouterr().out
        _LOG.info("%s under test: %s", model.name, out)
        assert (code, calls) == (2, [])
        assert "(model_unrated)" in out


@pytest.mark.parametrize(
    "case",
    [
        # The weights alone would fit: only the cache of the window does not.
        (_CARD_BASE + 200 * 2**10, 16, "-1", "2 of the 3 layers of judge g1.gguf"),
        # The first judge fits, the second does not: the first is not asked either.
        (_CARD_BASE + 2**20, 4096, "-1", "judge g2.gguf on the CPU (gpu_too_small)"),
        (_CARD.vram_free, 16, "2", "2 of the 3 layers of judge g1.gguf"),
    ],
    ids=["cache", "second", "part-asked"],
)
def test_a_judge_not_wholly_on_the_card_is_refused_before_any_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: tuple[int, int, str, str],
) -> None:
    """Catches a judge run half on the processor, and a misfit found after the first one's claims.

    A case is the card's free bytes, the second judge's tokens, the layers asked
    for and the words of the refusal.
    """
    free, tokens, layers, words = case
    eval_dir, source = _stored_run(tmp_path)
    models, calls, fake = _unrated_judges(monkeypatch, tmp_path, eval_dir, free, tokens)
    code = _judge(eval_dir, source, models, "--n-gpu-layers", layers)
    out = capsys.readouterr().out
    _LOG.info("%s\nfactory calls: %s", out, calls)
    assert code == 2
    assert f"refused: --n-gpu-layers {layers}: " in out
    assert words in out
    assert (calls, fake.completions) == ([], 0)
    assert not list((eval_dir / "results").glob("*-judge-*"))


# --------------------------------------------------------------------------- #
# run.py --calibrate, kappa and M9's calibrated gating
# --------------------------------------------------------------------------- #

_S, _U = "SUPPORTED", "UNSUPPORTED"  # the two verdicts and labels


def _agreement(both_s: int, both_u: int, a_only_s: int, b_only_s: int) -> tuple[list[str], ...]:
    """Two raters' labels from a 2x2 table's named cells."""
    a = [_S] * both_s + [_U] * both_u + [_S] * a_only_s + [_U] * b_only_s
    b = [_S] * both_s + [_U] * both_u + [_U] * a_only_s + [_S] * b_only_s
    return a, b


def test_kappa_values() -> None:
    """Catches a float kappa: 0.6 must gate exactly, never land at 0.5999."""
    gates = metrics.cohen_kappa(*_agreement(8, 8, 2, 2))
    short = metrics.cohen_kappa(*_agreement(7, 8, 3, 2))
    _LOG.info("8/8/2/2 -> %s, 7/8/3/2 -> %s", gates, short)
    assert gates is not None
    assert short is not None
    assert math.isclose(gates, 0.6)
    assert gates == Fraction(3, 5)
    assert gates >= metrics.KAPPA_BAR
    assert short == Fraction(1, 2)
    assert short < metrics.KAPPA_BAR
    assert metrics.cohen_kappa([_S] * 4, [_S] * 4) is None
    assert metrics.cohen_kappa([], []) is None


def _rows(mo_u: int, mo_s: int, written_u: int) -> list[tuple[str, str]]:
    return (
        [(_U, "model-output")] * mo_u
        + [(_S, "model-output")] * mo_s
        + [(_U, "written")] * written_u
    )


def test_written_rows_never_count_toward_the_bar() -> None:
    """Catches written rows counted: 9 + 5 UNSUPPORTED rows would reach the bar of 10."""
    short = _rows(9, 10, 5)
    enough = _rows(10, 10, 5)
    results = {
        len(labels): metrics.calibrate(
            labels, {judge: [label for label, _ in labels] for judge in ("j1", "j2")}
        )
        for labels in (short, enough)
    }
    _LOG.info("calibrations: %s", results)
    assert not results[len(short)].accepted
    assert not results[len(short)].gating
    assert results[len(enough)].accepted
    assert results[len(enough)].gating


def _label(claim: str, label: str, origin: str, labeller: str = "human") -> dict[str, object]:
    return {
        "claim": claim,
        "document": _DOC_ID,
        "label": label,
        "labeller": labeller,
        "origin": origin,
        "source_range": [0, 10],
    }


def _label_file(eval_dir: Path, rows: Sequence[Mapping[str, object]]) -> Path:
    folder = eval_dir / "calibration"
    folder.mkdir(exist_ok=True)
    path = folder / "en.jsonl"
    _ = path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _calibrate(eval_dir: Path, labels: Path, models: Sequence[Path], *flags: str) -> int:
    argv = ["--eval-dir", str(eval_dir), "--calibrate", str(labels), *flags]
    for model in models:
        argv += ["--judge-model", str(model)]
    return run.main(argv)


def _easy_errors_only(messages: Sequence[Mapping[str, str]], _kwargs: Mapping[str, object]) -> str:
    """Rejects every written claim and accepts every claim a summary made."""
    return _U if "Written" in _claim_of(messages) else _S


def test_calibration_gates_on_recall_not_accuracy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches gating on accuracy: 50 of 60 right (83 %) while missing every real error."""
    built = _judges(monkeypatch, _easy_errors_only)
    eval_dir, _ = _stored_run(tmp_path)
    models = _judge_files(tmp_path, eval_dir)
    rows = (
        [
            _label(f"Model claim {i}: the ferry sails at noon.", _U, "model-output")
            for i in range(10)
        ]
        + [
            _label(f"Model claim {i}: the ferry sails at six.", _S, "model-output")
            for i in range(10)
        ]
        + [_label(f"Written claim {i}: the ferry flies.", _U, "written") for i in range(40)]
        + [_label("Model claim: the ferry is wooden.", "MAYBE", "model-output")]
    )
    labels = _label_file(eval_dir, rows)

    code = _calibrate(eval_dir, labels.parent, models)
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    assert code == 0
    assert len([option for fake in built for option in fake.options]) == 2 * 60
    assert "invalid: en.jsonl line 61: label 'MAYBE'" in out
    folder = eval_dir / "calibration"
    record = cast("dict[str, object]", json.loads((folder / "calibration.json").read_text()))
    assert len(list(folder.glob("calibration-*.json"))) == 1
    shas = [hashlib.sha256(model.read_bytes()).hexdigest() for model in models]
    assert [entry["sha256"] for entry in cast("list[dict[str, str]]", record["judges"])] == shas
    assert record["judge_prompt_hash"] == judge.judge_prompt_hash()
    en = cast("dict[str, dict[str, object]]", record["languages"])["en"]
    _LOG.info("en: %s", en)
    assert en["accepted"] is True
    assert en["gating"] is False
    assert en["kappa"] == 1.0
    assert en["n"] == {
        "model_output_unsupported": 10,
        "model_output_supported": 10,
        "written": 40,
        "kappa": 60,
    }
    recalls = cast("dict[str, dict[str, float]]", en["recalls"])
    assert recalls[shas[0]] == {"unsupported": 0.0, "supported": 1.0, "written": 1.0}
    assert "M9 advisory" in out

    # The same set judged by judges that catch the real errors does gate.
    truth = [cast("str", row["label"]) for row in rows[:60]]
    good = metrics.calibrate(
        [(cast("str", row["label"]), cast("str", row["origin"])) for row in rows[:60]],
        {"j1": truth, "j2": truth},
    )
    assert good.gating


def test_calibration_refuses_self_labelled_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _ = _judges(monkeypatch, _easy_errors_only)
    eval_dir, _ = _stored_run(tmp_path)
    models = _judge_files(tmp_path, eval_dir)
    sha = hashlib.sha256(models[1].read_bytes()).hexdigest()
    codes: list[int] = []
    for labeller in ("model:G1", f"model:{sha.upper()}"):
        rows = [
            _label("Model claim: the ferry sails at six.", _S, "model-output"),
            _label("Model claim: the ferry sails at noon.", _U, "model-output", labeller),
        ]
        codes.append(_calibrate(eval_dir, _label_file(eval_dir, rows), models))
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    assert codes == [2, 2]
    assert out.count("a judge never labels its own calibration set") == 2
    assert _BUILD_EVENTS == []
    assert not (eval_dir / "calibration" / "calibration.json").exists()


_JUDGE_A, _JUDGE_B = "a" * 64, "b" * 64


_HELD: Mapping[str, object] = {"grammar": judge.JUDGE_GRAMMAR}
_FREE: Mapping[str, object] = {}  # a record written before the answer was held


def _judged_compare_file(
    path: Path, supported: int, judges: Sequence[str], hold: Mapping[str, object] = _HELD
) -> Path:
    """A compare file whose every case run has two judged claims per judge."""
    judged = {
        "judges": [{"sha256": sha, "family": "f"} for sha in judges],
        "prompt_hash": judge.judge_prompt_hash(),
        **hold,
    }
    _ = _compare_file(path, fields={"judged": judged})
    with path.open("a", encoding="utf-8") as fh:
        for case in _COMPARE_CASES:
            for sha in judges:
                score = {"supported": supported, "judged": 2, "unparsed": 0, "unjudged": 0}
                run.write_line(fh, {"kind": "m9", "case": case, "seed": 0, "judge": sha, **score})
    return path


def _calibration(
    eval_dir: Path,
    languages: Mapping[str, bool],
    judges: Sequence[str],
    hold: Mapping[str, object] = _HELD,
) -> None:
    folder = eval_dir / "calibration"
    folder.mkdir(exist_ok=True)
    record = {
        "judges": [{"sha256": sha, "family": "f"} for sha in judges],
        "judge_prompt_hash": judge.judge_prompt_hash(),
        **hold,
        "languages": {
            language: {"gating": gating, "primary": _JUDGE_A}
            for language, gating in languages.items()
        },
    }
    _ = (folder / "calibration.json").write_text(json.dumps(record), encoding="utf-8")


def test_m9_gates_only_in_calibrated_languages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches M9 gating where no calibration holds, or ignoring one that does."""
    pair = (_JUDGE_A, _JUDGE_B)
    b = _judged_compare_file(tmp_path / "b.jsonl", 2, pair)
    c = _judged_compare_file(tmp_path / "c.jsonl", 1, pair)
    primary, secondary = metrics.m9_name(_JUDGE_A), metrics.m9_name(_JUDGE_B)

    _calibration(tmp_path, {"en": True}, pair)
    gated_code, gated = _compared(tmp_path, b, c, capsys)
    _calibration(tmp_path, {"en": False, "de": True}, pair)
    advisory_code, advisory = _compared(tmp_path, b, c, capsys)
    _calibration(tmp_path, {"en": True}, (_JUDGE_A, "c" * 64))
    other_code, other = _compared(tmp_path, b, c, capsys)
    unjudged = _compare_file(tmp_path / "plain.jsonl")
    refused_code, refused = _compared(tmp_path, b, unjudged, capsys)

    def row(out: str, metric: str) -> str:
        return next(
            line
            for line in out.splitlines()
            if line.startswith("en/json/single") and f" {metric} " in line
        )

    assert gated_code == 1
    assert "M9 gates in: en" in gated
    assert row(gated, primary).endswith("regression")
    assert row(gated, secondary).endswith("report")
    assert advisory_code == 0
    assert "M9 gates in: de" in advisory
    assert row(advisory, primary).endswith("report")
    assert other_code == 0
    assert "differ from calibration.json" in other
    assert row(other, primary).endswith("report")
    assert refused_code == 2
    assert "M9 needs both arms judged; arm C is not" in refused


@pytest.mark.parametrize(
    ("calibrated", "arms", "gates"),
    [
        (_HELD, (_HELD, _HELD), True),
        (_FREE, (_FREE, _FREE), True),
        (_FREE, (_HELD, _HELD), False),
        (_HELD, (_FREE, _FREE), False),
        (_HELD, (_HELD, _FREE), False),
    ],
    ids=["held", "older", "older-calibration", "older-files", "one-older-file"],
)
def test_a_held_answer_and_a_free_one_never_gate_each_other(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    calibrated: Mapping[str, object],
    arms: tuple[Mapping[str, object], Mapping[str, object]],
    *,
    gates: bool,
) -> None:
    """A judge held to two words is another instrument than the one that spelled for itself.

    Catches recalls measured on one applied to the other, and older files that
    no longer gate among themselves.
    """
    pair = (_JUDGE_A, _JUDGE_B)
    b = _judged_compare_file(tmp_path / "b.jsonl", 2, pair, arms[0])
    c = _judged_compare_file(tmp_path / "c.jsonl", 1, pair, arms[1])
    _calibration(tmp_path, {"en": True}, pair, calibrated)
    code, out = _compared(tmp_path, b, c, capsys)
    assert code == int(gates)
    assert ("M9 gates in: en" in out) == gates
    assert ("M9 advisory" in out) != gates
