# SPDX-License-Identifier: MIT
"""Tests for ``scripts/eval/judge.py`` and ``run.py --judge``: claims, evidence, verdicts.

Fixtures are short project-written texts about a lighthouse keeper, a village
bakery and a river ferry.
"""

from __future__ import annotations

import hashlib
import json
import logging
import socket
import sys
from typing import TYPE_CHECKING, NoReturn, cast

import pytest
from typing_extensions import override

from docsummarizer import hardware, model_manager, native, provenance
from eval import judge, metrics, run
from tests.test_eval_runner import _built, _corpus, _EvalLLM, _fake_llama, _shell

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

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
    entries = [
        {
            "path": model.name,
            "sha256": hashlib.sha256(model.read_bytes()).hexdigest().upper(),
            "licence": "project",
            "family": f"family-{model.stem}",
        }
        for model in models[:listed]
    ]
    (eval_dir / "judges").mkdir()
    _ = (eval_dir / "judges" / "judges.json").write_text(
        json.dumps({"judges": entries}), encoding="utf-8"
    )
    return models


def _judge(eval_dir: Path, source: Path, models: Sequence[Path]) -> int:
    argv = ["--eval-dir", str(eval_dir), "--judge", source.name]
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
    assert judged["judges"] == [
        {"sha256": shas[0], "family": "family-g1"},
        {"sha256": shas[1], "family": "family-g2"},
    ]
    assert judged["prompt_hash"] == judge.judge_prompt_hash()
    assert judged["n_ctx"] == judge.JUDGE_N_CTX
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
