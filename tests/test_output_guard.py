# SPDX-License-Identifier: MIT
"""No completion hands its reasoning to a caller, against a scripted model (no llama-cpp)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

from docsummarizer.model_manager import (
    SUMMARY_TYPE_BRIEF,
    SUMMARY_TYPE_DETAILED,
    _Request,
    _Unusable,
)
from docsummarizer.non_thinking import ThinkingOutputError
from tests.pipeline_fakes import ScriptLLM, long_document, make_summarizer, short_document

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from docsummarizer.model_manager import (
        CreateChatCompletionResponse,
        CreateChatCompletionStreamResponse,
        _Completion,
    )

_LOG = logging.getLogger(__name__)
_MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


class _PiecesLLM(ScriptLLM):
    """Answers every call with the same pieces: joined when blocking, one a chunk when streamed."""

    def __init__(self, *pieces: str, reason: str = "stop") -> None:
        super().__init__(lambda _i, _m, _k: "".join(pieces), lambda _i: reason)
        self.pieces: tuple[str, ...] = pieces
        self.reason: str = reason

    @override
    def create_chat_completion(
        self, *, messages: Sequence[Mapping[str, str]], stream: bool = False, **kwargs: object
    ) -> CreateChatCompletionResponse | Iterator[CreateChatCompletionStreamResponse]:
        reply = super().create_chat_completion(messages=messages, stream=stream, **kwargs)
        return self._chunks() if stream else reply

    def _chunks(self) -> Iterator[CreateChatCompletionStreamResponse]:
        for piece in self.pieces:
            yield {"choices": [{"delta": {"content": piece}, "finish_reason": None}]}
        yield {"choices": [{"delta": {}, "finish_reason": self.reason}]}


def _request(*, streamed: bool) -> _Request:
    return _Request("auto", should_cancel=(lambda: False) if streamed else None)


def _complete(llm: ScriptLLM, req: _Request) -> _Completion:
    return make_summarizer(llm, 4096)._complete(req, "B1", _MESSAGES, max_tokens=700)


@pytest.mark.parametrize("streamed", [False, True], ids=["blocking", "streamed"])
@pytest.mark.parametrize(
    ("pieces", "expected"),
    [
        (("<thi", "nk>x</th", "ink>A"), "A"),
        (("x</th", "ink>A"), "A"),
        (("<thi", "nk>x"), None),
        (("<think>x</th", "ink>"), None),
    ],
    ids=["block", "orphan-close", "left-open", "only-reasoning"],
)
def test_output_guard_through_complete(
    *, streamed: bool, pieces: tuple[str, ...], expected: str | None
) -> None:
    """A leading reasoning block never leaves the completion, blocking or streamed.

    Mutations caught: the guard removed; the guard applied to each chunk, where
    a marker split across two chunks matches nothing.
    """
    llm = _PiecesLLM(*pieces)
    if expected is None:
        with pytest.raises(ThinkingOutputError):
            _ = _complete(llm, _request(streamed=streamed))
    else:
        assert _complete(llm, _request(streamed=streamed)).text == expected
    assert [call.stream for call in llm.calls] == [streamed]


@pytest.mark.parametrize("streamed", [False, True], ids=["blocking", "streamed"])
def test_run_stats_count_the_reasoning_too(*, streamed: bool) -> None:
    """The stats count what the model generated, not what was left of it.

    Mutation caught: the guard writing its result back before the call is
    recorded, so a run that spent its time reasoning reports a few tokens.
    """
    req = _request(streamed=streamed)
    reasoning = "<think>" + "x" * 300 + "</think>"
    assert _complete(_PiecesLLM(reasoning, "A"), req).text == "A"
    assert req.stats.finish().generated_tokens == len(reasoning + "A") // 3


def test_json_path_unchanged() -> None:
    """A JSON answer that quotes a closing tag keeps it.

    Mutation caught: a guard that cuts at the first ``</think>`` wherever it is.
    """
    answer = make_summarizer(_PiecesLLM('{"q": "a</think>b"}'), 4096)._chat_json(
        _request(streamed=False), "J1", "u", SUMMARY_TYPE_DETAILED, {}
    )
    assert answer == {"q": "a</think>b"}


def test_json_step_left_open_falls_back_to_prose() -> None:
    """A JSON step that only reasons is unusable, and the request still gives a summary.

    Mutation caught: the guard's error passed on by the JSON step, so one bad
    answer costs the whole request.
    """
    unusable = make_summarizer(_PiecesLLM("<think>x"), 4096)._chat_json(
        _request(streamed=False), "J1", "u", SUMMARY_TYPE_DETAILED, {}
    )
    assert unusable == _Unusable("error", "error: ThinkingOutputError")

    llm = ScriptLLM(lambda _i, _m, kw: "<think>x" if "response_format" in kw else "Prose.")
    result = make_summarizer(llm, 4096).summarize_structured(
        short_document(), SUMMARY_TYPE_DETAILED
    )
    assert (result.text, result.degraded_reason) == ("Prose.", "error")
    assert len(llm.calls) == 2


def test_guard_log_counts_not_text(caplog: pytest.LogCaptureFixture) -> None:
    """The strip leaves one record: a character count, never the reasoning."""
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        assert _complete(_PiecesLLM("<think>SECRET-7</think>A"), _request(streamed=False))
    messages = [record.getMessage() for record in caplog.records]
    assert sum("(23 chars)" in message for message in messages) == 1
    assert not any("SECRET-7" in message for message in messages)


def test_guard_beats_cut_short() -> None:
    """A summary cut inside its reasoning fails the request; it is no cut-short summary.

    Mutation caught: the guard's error swallowed on a prose step, so the user
    reads half a thought marked as a summary that ran long.
    """
    with pytest.raises(ThinkingOutputError):
        _ = _complete(_PiecesLLM("<think>x", reason="length"), _request(streamed=False))
    with pytest.raises(ThinkingOutputError):
        _ = make_summarizer(_PiecesLLM("<think>x", reason="length"), 4096).summarize_structured(
            short_document(), SUMMARY_TYPE_BRIEF
        )


def test_one_reasoning_partial_fails_a_long_brief() -> None:
    """One part that only reasons fails the request rather than going missing from it.

    Mutation caught: the part dropped, or its reasoning fed to the reduce step.
    """
    llm = ScriptLLM(lambda i, _m, _k: "<think>x" if i == 1 else f"Partial {i}.")
    with pytest.raises(ThinkingOutputError):
        _ = make_summarizer(llm, 4096).summarize_structured(long_document(), SUMMARY_TYPE_BRIEF)
    _LOG.info("calls before the request failed: %s", len(llm.calls))
    assert len(llm.calls) == 2
