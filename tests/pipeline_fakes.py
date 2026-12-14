# SPDX-License-Identifier: MIT
"""A scripted model and the summary paths the pipeline tests drive it through.

Not collected (no ``test_`` prefix): the pipeline tests import it, so every
test builds its summarizer and its model one way.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, TypeAlias, cast

from docsummarizer.model_manager import (
    _SUMMARY_INSTRUCTIONS,
    SUMMARY_TYPE_BRIEF,
    SUMMARY_TYPE_DETAILED,
    SUMMARY_TYPE_STRUCTURED,
    ChatModel,
    Summarizer,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from docsummarizer.model_manager import (
        CreateChatCompletionResponse,
        CreateChatCompletionStreamResponse,
    )

# A reply script: (call index, messages, keyword arguments) -> the reply text.
Respond: TypeAlias = Callable[[int, Sequence[Mapping[str, str]], Mapping[str, object]], str]
# A finish script: call index -> the finish reason that call reports.
Finish: TypeAlias = Callable[[int], "str | None"]

# The steps that answer in JSON, by the pipeline's step ids.
JSON_STEPS = frozenset({"J1", "JM", "CG", "CT"})
# Read from the system turn, never from the call's options: a JSON step sent
# with prose options must still be classified JSON.
JSON_SYSTEM_MARK = "Output ONLY valid JSON"


@dataclass(frozen=True)
class Call:
    """One completion the scripted model received."""

    messages: list[dict[str, str]]
    kwargs: dict[str, object]
    stream: bool
    prompt_tokens: int  # system + user contents through the fake tokenizer

    @property
    def user(self) -> str:
        """The user turn's text."""
        return self.messages[-1]["content"]


def tokens(text: bytes) -> list[int]:
    """1 token per 3 UTF-8 bytes: about 3 characters of Latin text, 1 per CJK character."""
    return [0] * (len(text) // 3)


class ScriptLLM:
    """A model stand-in answering every completion from a script, recording each call.

    ``resets`` holds the call count at each ``reset()``, so ``[0]`` is one reset
    before the first completion.
    """

    def __init__(self, respond: Respond, finish: Finish | None = None) -> None:
        """Answer from ``respond``; ``finish`` gives each call's finish reason (default stop)."""
        self.respond: Respond = respond
        self.finish: Finish | None = finish
        self.calls: list[Call] = []
        self.resets: list[int] = []

    def tokenize(self, text: bytes, *, add_bos: bool = True) -> list[int]:
        """The fake token ids of ``text``."""
        del add_bos  # the fake counts content only
        return tokens(text)

    def reset(self) -> None:
        """Record the call count at the reset."""
        self.resets.append(len(self.calls))

    def create_chat_completion(
        self, *, messages: Sequence[Mapping[str, str]], stream: bool = False, **kwargs: object
    ) -> CreateChatCompletionResponse | Iterator[CreateChatCompletionStreamResponse]:
        """Record the call and answer it from the script, streamed or not."""
        index = len(self.calls)
        prompt = sum(len(tokens(m["content"].encode("utf-8"))) for m in messages)
        self.calls.append(Call([dict(m) for m in messages], dict(kwargs), stream, prompt))
        text = self.respond(index, messages, kwargs)
        reason = self.finish(index) if self.finish is not None else "stop"
        if stream:
            return _stream(text, reason)
        return {
            "choices": [
                {"message": {"role": "assistant", "content": text}, "finish_reason": reason}
            ]
        }


def _stream(text: str, reason: str | None) -> Iterator[CreateChatCompletionStreamResponse]:
    """The reply in two pieces, then an empty chunk: only the last carries the finish reason."""
    half = len(text) // 2
    for piece in (text[:half], text[half:]):
        yield {"choices": [{"delta": {"content": piece}, "finish_reason": None}]}
    yield {"choices": [{"delta": {}, "finish_reason": reason}]}


def make_summarizer(llm: object, n_ctx: int) -> Summarizer:
    """A Summarizer around ``llm`` without running ``__init__`` (no llama-cpp needed)."""
    s = object.__new__(Summarizer)
    s.llm = cast("ChatModel", llm)
    s.n_ctx = n_ctx
    return s


# Project-written documents: every sentence is whole and distinct.
QUOTE = "Entry 0: the river mill on the north bank ground 0 sacks of barley."


def document(sentences: int) -> str:
    """``sentences`` numbered sentences about a river mill, about 24 tokens each."""
    return " ".join(
        f"Entry {i}: the river mill on the north bank ground {i} sacks of barley."
        for i in range(sentences)
    )


def short_document() -> str:
    """A document every step fits in one part."""
    return document(6)


def long_document() -> str:
    """About 9,600 tokens: several parts at ``n_ctx`` 4096 on every path."""
    return document(400)


DETAILED_REPLY = json.dumps(
    {
        "lead": "The mill grinds barley.",
        "points": [{"text": f"The mill reports day {i}.", "quote": QUOTE} for i in range(3)],
    }
)
STRUCTURED_REPLY = json.dumps(
    {
        "sections": {
            "PURPOSE": [{"text": "It records the mill's work.", "quote": QUOTE}],
            "METHOD": [{"text": "It counts sacks daily.", "quote": QUOTE}],
            "RESULTS": [{"text": "The mill ground barley.", "quote": QUOTE}],
            "CONCLUSIONS": [{"text": "The mill is busy."}],
        }
    }
)
JUNK_REPLY = "not json {{{ at all"
# Parses, but carries no point in any shape: the "empty" class.
EMPTY_REPLY = json.dumps({"lead": "", "points": [], "sections": {}})
# The message of a failing JSON call: stands for document text an exception can carry.
ERROR_MARKER = "Entry 0: the river mill ground barley in an error message."


def answer(json_reply: str) -> Respond:
    """JSON calls get ``json_reply``; prose calls a short numbered paragraph."""

    def respond(
        index: int, _messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]
    ) -> str:
        if "response_format" in kwargs:
            return json_reply
        return f"Prose summary {index}."

    return respond


def fail_json(
    index: int, messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]
) -> str:
    """JSON calls raise ``RuntimeError(ERROR_MARKER)``: the "error" class; prose calls answer."""
    if "response_format" in kwargs:
        raise RuntimeError(ERROR_MARKER)
    return answer(JUNK_REPLY)(index, messages, kwargs)


# Consolidation answers choosing valid pool ids: the first part's points, whose
# quotes are the only ones located.
DETAILED_CT_REPLY = json.dumps({"lead": "The mill grinds barley all year.", "select": [0, 2]})
STRUCTURED_CT_REPLY = json.dumps(
    {
        "sections": {"PURPOSE": [0], "METHOD": [1], "RESULTS": [2]},
        "conclusions": ["The mill is busy all year."],
    }
)
POOL_MARK = "\n\nPoints:\n"


def consolidate(map_reply: str, ct_reply: str, *, junk_at: int | None = None) -> Respond:
    """Map calls get ``map_reply``, consolidation ``ct_reply``; call ``junk_at`` gets junk."""

    def respond(
        index: int, messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]
    ) -> str:
        if index == junk_at:
            return JUNK_REPLY
        if "response_format" in kwargs and POOL_MARK in messages[-1]["content"]:
            return ct_reply
        return answer(map_reply)(index, messages, kwargs)

    return respond


def padded(text: str, length: int) -> str:
    """``text`` lengthened with filler sentences to ``length`` fake tokens."""
    filler = " The record goes on."
    return (text + filler * (3 * length // len(filler) + 1))[: 3 * length]


def maximal(json_reply: str) -> Respond:
    """JSON calls get ``json_reply``; every prose call a reply as long as its ``max_tokens``."""

    def respond(
        index: int, _messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]
    ) -> str:
        if "response_format" in kwargs:
            return json_reply
        return padded(f"Prose summary {index}.", cast("int", kwargs["max_tokens"]))

    return respond


def long_points(summary_type: str, length: int) -> str:
    """A map answer whose three points are each ``length`` fake tokens long."""
    texts = [padded(f"The mill reports day {i}.", length) for i in range(3)]
    points = [{"text": text, "quote": QUOTE} for text in texts]
    if summary_type == SUMMARY_TYPE_DETAILED:
        return json.dumps({"lead": "The mill grinds barley.", "points": points})
    sections = dict(
        zip(("PURPOSE", "METHOD", "RESULTS"), ([point] for point in points), strict=True)
    )
    return json.dumps({"sections": {**sections, "CONCLUSIONS": [{"text": "The mill is busy."}]}})


# A consolidation answer choosing every id it is shown: its whole input.
WHOLE_CHOICE = json.dumps({"lead": "The mill grinds barley all year.", "select": list(range(99))})
# At n_ctx 4096: 12 Detailed parts whose pool needs two group levels before CT.
LEVELS_DOCUMENT_SENTENCES = 900
LEVELS_POINT_TOKENS = 250
# Points so long that every group holds one part, so a level cannot shrink.
WIDE_POINT_TOKENS = 500


class PipelinePath(NamedTuple):
    """One path through the pipeline: its label, type, document and reply script."""

    label: str
    summary_type: str
    document: Callable[[], str]
    respond: Respond


PATHS: list[PipelinePath] = [
    PipelinePath("brief-1", SUMMARY_TYPE_BRIEF, short_document, answer(JUNK_REPLY)),
    PipelinePath("brief-k", SUMMARY_TYPE_BRIEF, long_document, answer(JUNK_REPLY)),
    PipelinePath("detailed-1", SUMMARY_TYPE_DETAILED, short_document, answer(DETAILED_REPLY)),
    PipelinePath("detailed-k", SUMMARY_TYPE_DETAILED, long_document, answer(DETAILED_REPLY)),
    PipelinePath("structured-1", SUMMARY_TYPE_STRUCTURED, short_document, answer(STRUCTURED_REPLY)),
    PipelinePath("structured-k", SUMMARY_TYPE_STRUCTURED, long_document, answer(STRUCTURED_REPLY)),
    # J1 unusable in each class, then F1: parse, empty, error.
    PipelinePath("detailed-1-unusable", SUMMARY_TYPE_DETAILED, short_document, answer(JUNK_REPLY)),
    PipelinePath(
        "structured-1-empty-unusable", SUMMARY_TYPE_STRUCTURED, short_document, answer(EMPTY_REPLY)
    ),
    PipelinePath("detailed-1-error-unusable", SUMMARY_TYPE_DETAILED, short_document, fail_json),
    # k > 1: the plain -k paths answer consolidation with a map reply, which
    # selects nothing, so the deterministic pick builds the result.
    PipelinePath(
        "detailed-consolidated-k",
        SUMMARY_TYPE_DETAILED,
        long_document,
        consolidate(DETAILED_REPLY, DETAILED_CT_REPLY),
    ),
    PipelinePath(
        "structured-consolidated-k",
        SUMMARY_TYPE_STRUCTURED,
        long_document,
        consolidate(STRUCTURED_REPLY, STRUCTURED_CT_REPLY),
    ),
    # The second part's map is unusable: its prose partial, then the next part.
    PipelinePath(
        "detailed-part-failed-k",
        SUMMARY_TYPE_DETAILED,
        long_document,
        consolidate(DETAILED_REPLY, DETAILED_CT_REPLY, junk_at=1),
    ),
    # Every part unusable: each part's prose partial, then FS over the partials.
    PipelinePath(
        "detailed-all-unusable-k", SUMMARY_TYPE_DETAILED, long_document, answer(JUNK_REPLY)
    ),
    # Partials too long for FS together: FR levels first.
    PipelinePath(
        "structured-all-unusable-fr-k",
        SUMMARY_TYPE_STRUCTURED,
        long_document,
        maximal(JUNK_REPLY),
    ),
    PipelinePath(
        "detailed-levels-k",
        SUMMARY_TYPE_DETAILED,
        lambda: document(LEVELS_DOCUMENT_SENTENCES),
        consolidate(long_points(SUMMARY_TYPE_DETAILED, LEVELS_POINT_TOKENS), DETAILED_CT_REPLY),
    ),
    # Every group is one part, so its consolidation cannot shrink the pool.
    PipelinePath(
        "detailed-no-shrink-k",
        SUMMARY_TYPE_DETAILED,
        long_document,
        consolidate(long_points(SUMMARY_TYPE_DETAILED, WIDE_POINT_TOKENS), WHOLE_CHOICE),
    ),
]


def classify(call: Call, summary_type: str, k: int) -> str:
    """The step id of ``call``, from its prompt shape and the run's type and part count.

    A group's consolidation (CG) has CT's prompt shape, so one call alone reads
    as CT; ``steps`` tells them apart by order.
    """
    user = call.user
    if JSON_SYSTEM_MARK in call.messages[0]["content"]:
        if "Points:" in user:
            return "CT"
        return "J1" if k == 1 else "JM"
    if "Section summaries:" in user:
        if summary_type == SUMMARY_TYPE_BRIEF:
            return "BR"
        return "FR" if _SUMMARY_INSTRUCTIONS[SUMMARY_TYPE_BRIEF] in user else "FS"
    if summary_type == SUMMARY_TYPE_BRIEF:
        return "B1" if k == 1 else "BM"
    return "F1" if k == 1 else "PP"


def steps(
    calls: Sequence[Call], summary_type: str, k: int, *, ends_on_ct: bool = True
) -> list[str]:
    """The step id of each call of one finished run: every consolidation but CT is a CG.

    ``ends_on_ct`` is False for a run whose hierarchy stopped on a level that
    did not shrink: it runs no CT, so its every consolidation is a CG.
    """
    found = [classify(call, summary_type, k) for call in calls]
    last = max((i for i, step in enumerate(found) if step == "CT"), default=-1)
    return [
        "CG" if step == "CT" and (i != last or not ends_on_ct) else step
        for i, step in enumerate(found)
    ]
