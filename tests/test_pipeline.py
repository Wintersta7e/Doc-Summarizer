# SPDX-License-Identifier: MIT
"""The summary pipeline's contract, against a scripted model (no llama-cpp)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from tests.pipeline_fakes import (
    JSON_STEPS,
    PATHS,
    ScriptLLM,
    classify,
    make_summarizer,
)

if TYPE_CHECKING:
    import pytest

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
            s._cancel_check = (lambda: False) if streamed else None
            done = s._complete("J1", _MESSAGES, max_tokens=700, seed=0)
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
