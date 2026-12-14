# SPDX-License-Identifier: MIT
"""Which language every model call of a request is told to write in.

Documents are written for this file.
"""

from __future__ import annotations

import json
import logging
import re
from functools import partial
from typing import TYPE_CHECKING, TypedDict, cast

from typing_extensions import override

from docsummarizer import language as language_module
from docsummarizer.gguf import N_CTX_FLOOR
from docsummarizer.model_manager import (
    _SUMMARY_INSTRUCTIONS,
    BRIEF_SENTENCES,
    LANGUAGE_AUTO,
    SUMMARY_TYPE_BRIEF,
    SUMMARY_TYPE_DETAILED,
    SUMMARY_TYPE_STRUCTURED,
    ChatModel,
    CreateChatCompletionResponse,
    StructuredSummary,
    Summarizer,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import pytest

_LOG = logging.getLogger(__name__)

_GERMAN_MARKER = "Im Dorf am Fluss"
_SENTINEL = "Quellwasserhüterin"
_GERMAN_SENTENCES = (
    "Die Brücke aus Stein verbindet die beiden Ufer seit vielen Generationen.",
    "Am Samstag verkaufen die Bauern auf dem Markt Äpfel, Käse und Honig.",
    "Der Fluss führt im Frühling viel Wasser, weil der Schnee in den Bergen schmilzt.",
    "Die Kinder lernen in der kleinen Schule neben der Kirche lesen und rechnen.",
    "Im Herbst feiern die Leute ein Fest, und die Straße wird mit Laternen geschmückt.",
    "Ein alter Fischer erzählt den Besuchern gern vom Hochwasser vor fünfzig Jahren.",
    "Die Gemeinde hat beschlossen, am Ufer einen neuen Weg für Fußgänger anzulegen.",
)


def _german_paragraph(index: int) -> str:
    rotated = " ".join(_GERMAN_SENTENCES[(index + k) % len(_GERMAN_SENTENCES)] for k in range(4))
    return f"{_GERMAN_MARKER} leben etwa dreihundert Menschen. {rotated}"


_SHORT_GERMAN = _german_paragraph(0)
# 24 paragraphs: long enough to split for every summary type at N_CTX_FLOOR.
_GERMAN = "\n\n".join(
    [f"{_german_paragraph(0)} Die {_SENTINEL} prüft jeden Morgen den Brunnen."]
    + [_german_paragraph(i) for i in range(1, 24)]
)
_DIGITS = "\n\n".join(f"{i:04d} {i * 7:05d} {i * 13:06d}" for i in range(400))
_ENGLISH_SENTENCES = (
    "The village by the river is home to about three hundred people.",
    "A stone bridge has joined its two banks for many generations.",
    "Farmers from nearby places sell apples, cheese and honey at the Saturday market.",
    "In spring the river runs high because the snow melts in the mountains.",
    "Children learn to read and count in the small school beside the church.",
    "An old fisherman likes to tell visitors about the flood of fifty years ago.",
)
_LONG_PARTIAL = " ".join(_ENGLISH_SENTENCES * 6)

_CLAUSE = (
    'Copy each "quote" exactly as it appears in the document, in the document\'s own '
    "language; never translate a quote."
)
_PROSE_GERMAN = (
    "Write the summary in German, even when the document is written in another language."
)
_JSON_DETAILED_GERMAN = _CLAUSE + ' Write "lead" and every "text" in German.'
_JSON_STRUCTURED_GERMAN = _CLAUSE + ' Write every "text" in German.'
_JSON_GERMAN = {
    SUMMARY_TYPE_DETAILED: _JSON_DETAILED_GERMAN,
    SUMMARY_TYPE_STRUCTURED: _JSON_STRUCTURED_GERMAN,
}
# Consolidation answers with ids, so it names only the fields it writes.
_CONSOLIDATION_GERMAN = {
    SUMMARY_TYPE_DETAILED: _CLAUSE + ' Write "lead" in German.',
    SUMMARY_TYPE_STRUCTURED: _CLAUSE + ' Write every "conclusions" entry in German.',
}


def _json_german(summary_type: str, call: _Call) -> str:
    """The German directive of JSON ``call``: a consolidation's, or the map's and single pass's."""
    table = _CONSOLIDATION_GERMAN if "\n\nPoints:\n" in call["user"] else _JSON_GERMAN
    return table[summary_type]


_V3 = (
    "Write the summary in the language the body of the document is written in. "
    "Do not switch to English unless the document itself is in English. "
    "Isolated foreign-language names, acronyms and technical terms do not change the language."
)
_V3_FIRST_SENTENCE = "Write the summary in the language the body of the document is written in."

_DETAILED_REPLY = json.dumps(
    {
        "lead": "Ein Dorf am Fluss.",
        "points": [{"text": f"Punkt {i}", "quote": _GERMAN_SENTENCES[i]} for i in range(3)],
    }
)
_STRUCTURED_REPLY = json.dumps(
    {
        "sections": {
            "PURPOSE": [{"text": "Zweck", "quote": _GERMAN_SENTENCES[0]}],
            "METHOD": [{"text": "Vorgehen", "quote": _GERMAN_SENTENCES[1]}],
            "RESULTS": [{"text": "Ergebnis", "quote": _GERMAN_SENTENCES[2]}],
            "CONCLUSIONS": [{"text": "Schluss"}],
        }
    }
)
_REPLIES = {SUMMARY_TYPE_DETAILED: _DETAILED_REPLY, SUMMARY_TYPE_STRUCTURED: _STRUCTURED_REPLY}
# A JSON reply that does not parse: the structured path falls back to prose.
_FORCED_FALLBACK = "not json"
# Every structured request kind: the three types, then Detailed forced to fall back.
_STRUCTURED_REQUESTS: tuple[tuple[str, str | None], ...] = (
    (SUMMARY_TYPE_BRIEF, None),
    (SUMMARY_TYPE_DETAILED, None),
    (SUMMARY_TYPE_STRUCTURED, None),
    (SUMMARY_TYPE_DETAILED, _FORCED_FALLBACK),
)


class _Call(TypedDict):
    """One ``create_chat_completion`` call the fake received."""

    system: str
    user: str
    json: bool


class _RecordingLLM:
    """Records every chat call; answers JSON steps with ``json_reply``.

    A prose step whose prompt holds the German marker gets ``long_partial``, so a
    multi-chunk German document produces partials long enough to recurse on.
    """

    def __init__(
        self, json_reply: str = _DETAILED_REPLY, long_partial: str = _LONG_PARTIAL
    ) -> None:
        self.calls: list[_Call] = []
        self.json_reply: str = json_reply
        self.long_partial: str = long_partial
        self.resets: list[int] = []  # the call count at each reset

    def tokenize(self, text: bytes, **_options: bool) -> list[int]:
        return [0] * (len(text) // 3)

    def reset(self) -> None:
        self.resets.append(len(self.calls))

    def create_chat_completion(
        self, *, messages: Sequence[Mapping[str, str]], **kwargs: object
    ) -> CreateChatCompletionResponse:
        system, user = messages[0]["content"], messages[1]["content"]
        is_json = "response_format" in kwargs
        self.calls.append({"system": system, "user": user, "json": is_json})
        if is_json:
            content = self.json_reply
        elif _GERMAN_MARKER in user:
            content = self.long_partial
        else:
            content = "S"
        return {
            "choices": [
                {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ]
        }


def _shell(llm: object, n_ctx: int = 8192) -> Summarizer:
    """Build a Summarizer without running __init__ (no llama-cpp needed)."""
    s = object.__new__(Summarizer)
    s.llm = cast("ChatModel", llm)
    s.n_ctx = n_ctx
    return s


def _structured(
    summary_type: str, text: str, n_ctx: int, language: str, json_reply: str | None = None
) -> tuple[StructuredSummary, list[_Call]]:
    default_reply = _REPLIES.get(summary_type, _DETAILED_REPLY)
    llm = _RecordingLLM(json_reply if json_reply is not None else default_reply)
    result = _shell(llm, n_ctx).summarize_structured(text, summary_type, language=language)
    return result, llm.calls


def _structured_calls(
    summary_type: str, text: str, n_ctx: int, language: str, json_reply: str | None = None
) -> list[_Call]:
    return _structured(summary_type, text, n_ctx, language, json_reply)[1]


def _prose_calls(summary_type: str, text: str, n_ctx: int, language: str) -> list[_Call]:
    llm = _RecordingLLM()
    _ = _shell(llm, n_ctx).summarize(text, summary_type, language=language)
    return llm.calls


def _directive(call: _Call) -> str:
    """The directive the user turn ends with, after the document."""
    return call["user"].rsplit("\n\n", 1)[-1]


def _last_line(call: _Call) -> str:
    return call["user"].rsplit("\n", 1)[-1]


def _count_detector_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Wrap ``detect_language`` with a spy; the returned list grows per call."""
    seen: list[str] = []
    real = language_module.detect_language

    def spy(text: str) -> str | None:
        seen.append(text)
        return real(text)

    monkeypatch.setattr(language_module, "detect_language", spy)
    return seen


def test_long_documents_split_at_the_floor() -> None:
    """The documents the multi-part legs below use split for every type at ``N_CTX_FLOOR``.

    Catches: a shell context or document size at which a "multi-part" case
    runs one single pass, so its leg checks nothing past the first step. A
    usable single pass is one call; more calls mean the document was cut.
    """
    calls = {
        (name, summary_type, language, run.__name__): len(
            run(summary_type, text, N_CTX_FLOOR, language)
        )
        for name, text in (("german", _GERMAN), ("digits", _DIGITS))
        for summary_type in (SUMMARY_TYPE_BRIEF, SUMMARY_TYPE_DETAILED, SUMMARY_TYPE_STRUCTURED)
        for language in ("German", LANGUAGE_AUTO)
        for run in (_prose_calls, _structured_calls)
    }
    _LOG.info("calls per request at n_ctx %d: %s", N_CTX_FLOOR, calls)
    assert all(count > 1 for count in calls.values()), calls


def test_brief_instruction_is_built_from_brief_sentences() -> None:
    """Catches: a change to the sentence range that leaves the prompt unchanged, or vice versa."""
    brief = _SUMMARY_INSTRUCTIONS[SUMMARY_TYPE_BRIEF]

    assert brief == (
        "Summarize the document below in one concise paragraph (3-5 sentences), "
        "focusing on the main topic, key findings, and conclusions."
    )
    assert f"({BRIEF_SENTENCES[0]}-{BRIEF_SENTENCES[1]} sentences)" in brief


def test_json_steps_carry_the_quote_clause() -> None:
    """Catches: `_chat_json` sending the prose `_language_directive`.

    That is the shipped behaviour, where quotes came back translated.
    """

    def auto(_call: _Call) -> str:
        return f"{_V3} {_CLAUSE}"

    def none(_call: _Call) -> str:
        return ""

    runs: list[tuple[Callable[[_Call], str], list[_Call]]] = [
        (
            partial(_json_german, summary_type) if language == "German" else auto,
            _structured_calls(summary_type, text, n_ctx, language),
        )
        for summary_type in (SUMMARY_TYPE_DETAILED, SUMMARY_TYPE_STRUCTURED)
        for text, n_ctx, language in (
            (_SHORT_GERMAN, 8192, "German"),
            (_GERMAN, N_CTX_FLOOR, "German"),
            (_DIGITS, N_CTX_FLOOR, "German"),
            (_DIGITS, N_CTX_FLOOR, LANGUAGE_AUTO),
        )
    ]
    runs.extend(
        (none, _structured_calls(SUMMARY_TYPE_BRIEF, _SHORT_GERMAN, 8192, language))
        for language in ("German", LANGUAGE_AUTO)
    )

    counts = {"json single": 0, "json map": 0, "json consolidation": 0, "prose": 0}
    for expected, calls in runs:
        json_calls = [call for call in calls if call["json"]]
        for call in json_calls:
            assert _CLAUSE in call["system"]
            assert _directive(call) == expected(call)
            counts["json consolidation"] += "\n\nPoints:\n" in call["user"]
        for call in calls:
            if not call["json"]:
                assert _CLAUSE not in call["system"]
                assert _CLAUSE not in call["user"]
                counts["prose"] += 1
        counts["json single" if len(json_calls) == 1 else "json map"] += len(json_calls)

    _LOG.info("calls checked per path: %s", counts)
    assert all(count > 0 for count in counts.values()), counts


def test_explicit_names_reach_every_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches: Structured naming a "lead" field it does not have.

    Also catches a step detecting a language when one was given.
    """
    detected = _count_detector_calls(monkeypatch)
    checked = 0

    prose = [
        call
        for summary_type in (SUMMARY_TYPE_BRIEF, SUMMARY_TYPE_DETAILED)
        for text, n_ctx in ((_SHORT_GERMAN, 8192), (_GERMAN, N_CTX_FLOOR))
        for call in _prose_calls(summary_type, text, n_ctx, "German")
        if not call["json"]  # Detailed's JSON steps are checked below
    ]
    for call in prose:
        assert _PROSE_GERMAN in call["system"]
        assert _last_line(call) == _PROSE_GERMAN
    checked += len(prose)

    for summary_type in _JSON_GERMAN:
        json_calls = [
            call
            for text, n_ctx in ((_SHORT_GERMAN, 8192), (_GERMAN, N_CTX_FLOOR))
            for call in _structured_calls(summary_type, text, n_ctx, "German")
            if call["json"]
        ]
        for call in json_calls:
            directive = _json_german(summary_type, call)
            assert directive in call["system"]
            assert _directive(call) == directive
            if summary_type == SUMMARY_TYPE_STRUCTURED:
                assert '"lead"' not in _directive(call)
        checked += len(json_calls)

    swahili_prose = _prose_calls(SUMMARY_TYPE_BRIEF, _SHORT_GERMAN, 8192, "Swahili")
    swahili_json = [
        call
        for call in _structured_calls(SUMMARY_TYPE_DETAILED, _SHORT_GERMAN, 8192, "Swahili")
        if call["json"]
    ]
    assert swahili_prose
    assert swahili_json
    assert _directive(swahili_prose[0]).startswith(
        "Write the summary in Swahili, even when the document is written in another language."
    )
    assert _directive(swahili_json[0]) == (_CLAUSE + ' Write "lead" and every "text" in Swahili.')
    checked += len(swahili_prose) + len(swahili_json)

    _LOG.info("calls checked: %d", checked)
    assert checked > 0
    assert detected == []


def test_auto_resolves_once_to_the_detected_name_in_every_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catches: an entry point passing ``normalize_language(language)``, not the resolved name.

    That is the shipped ``auto`` sentence. Also catches any internal path
    re-resolving on its own input: the recursion would detect the English partials.
    """
    requests: list[tuple[str, Callable[[], list[_Call]]]] = [
        (
            SUMMARY_TYPE_BRIEF,
            partial(_prose_calls, SUMMARY_TYPE_BRIEF, _GERMAN, N_CTX_FLOOR, LANGUAGE_AUTO),
        ),
        *(
            (
                summary_type,
                partial(
                    _structured_calls, summary_type, _GERMAN, N_CTX_FLOOR, LANGUAGE_AUTO, reply
                ),
            )
            for summary_type, reply in _STRUCTURED_REQUESTS
        ),
    ]

    checked = 0
    recursed = False
    for summary_type, run in requests:
        for call in run():
            assert _V3_FIRST_SENTENCE not in call["system"]
            assert _V3_FIRST_SENTENCE not in call["user"]
            if call["json"]:
                directive = _json_german(summary_type, call)
                assert directive in call["system"]
                assert _directive(call) == directive
            else:
                assert _PROSE_GERMAN in call["system"]
                assert _last_line(call) == _PROSE_GERMAN
                recursed = recursed or _ENGLISH_SENTENCES[0] in call["user"]
            checked += 1
    assert recursed, "no prose call re-summarized the English partials"

    seen = _count_detector_calls(monkeypatch)
    per_request: list[int] = []
    for _, run in requests:
        before = len(seen)
        _ = run()
        per_request.append(len(seen) - before)

    _LOG.info("completions checked: %d; detector calls per request: %s", checked, per_request)
    assert checked > 0
    assert per_request == [1] * len(requests)


def test_undetected_document_gets_the_fallback_directive() -> None:
    """Catches: a document with no detectable language losing the relative directive."""
    calls = _prose_calls(SUMMARY_TYPE_DETAILED, _DIGITS, N_CTX_FLOOR, LANGUAGE_AUTO)
    results: list[StructuredSummary] = []
    for summary_type, reply in _STRUCTURED_REQUESTS[1:]:
        result, run_calls = _structured(summary_type, _DIGITS, N_CTX_FLOOR, LANGUAGE_AUTO, reply)
        results.append(result)
        calls.extend(run_calls)

    json_directive = f"{_V3} {_CLAUSE}"
    counts = {"json": 0, "prose": 0}
    for call in calls:
        if call["json"]:
            assert json_directive in call["system"]
            assert _directive(call) == json_directive
            counts["json"] += 1
        else:
            assert _V3 in call["system"]
            assert _last_line(call) == _V3
            counts["prose"] += 1

    _LOG.info("calls checked: %s", counts)
    assert all(count > 0 for count in counts.values()), counts
    assert [result.language for result in results] == [LANGUAGE_AUTO] * len(results)


def test_result_carries_the_resolved_language() -> None:
    """Catches: a path that returns a result without the resolved language.

    The Brief and fallback returns are built separately from the structured one.
    """
    checked = 0
    for requested, text, expected in (
        (" Swahili ", _SHORT_GERMAN, "Swahili"),
        (LANGUAGE_AUTO, _GERMAN, "German"),
        (LANGUAGE_AUTO, _DIGITS, LANGUAGE_AUTO),
    ):
        for summary_type, reply in _STRUCTURED_REQUESTS:
            result, _ = _structured(summary_type, text, 8192, requested, reply)
            assert result.language == expected, (requested, summary_type, reply)
            checked += 1

    _LOG.info("results checked: %d", checked)
    assert checked > 0


class _Messages(logging.Handler):
    """Collects the messages the app logger emits, each exactly once.

    caplog's handler also sits on the root logger, so attaching it to the
    propagating app logger would see every record twice.
    """

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.messages: list[str] = []

    @override
    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def test_one_language_log_line_per_request() -> None:
    """Catches: a request logging its language more than once, or not at all."""
    app_logger = logging.getLogger("DocSummarizer")
    handler = _Messages()
    app_logger.addHandler(handler)
    pattern = re.compile(r"language=\S.* \((chosen|detected|undetected)\)")
    requests: list[Callable[[], list[_Call]]] = [
        partial(_prose_calls, summary_type, _GERMAN, N_CTX_FLOOR, language)
        for summary_type in (SUMMARY_TYPE_BRIEF, SUMMARY_TYPE_DETAILED)
        for language in (LANGUAGE_AUTO, "German")
    ]
    requests.extend(
        partial(_structured_calls, summary_type, text, N_CTX_FLOOR, language, reply)
        for summary_type, reply in _STRUCTURED_REQUESTS
        for text, language in ((_GERMAN, LANGUAGE_AUTO), (_GERMAN, "German"), (_DIGITS, "auto"))
    )

    scanned = 0
    try:
        for run in requests:
            handler.messages.clear()
            _ = run()
            messages = handler.messages
            assert sum(bool(pattern.search(message)) for message in messages) == 1, messages
            assert sum("language=" in message for message in messages) == 1, messages
            assert not any(_SENTINEL in message for message in messages)
            scanned += len(messages)
    finally:
        app_logger.removeHandler(handler)

    _LOG.info("records scanned: %d over %d requests", scanned, len(requests))
    assert scanned > 0


def test_task_echo_heading_is_not_stripped() -> None:
    """Guards the rule that no code strips a title and no prompt forbids one."""
    heading = "**Zusammenfassung:**\nDer Text beschreibt ein Dorf."
    # No JSON answer, so Detailed falls back to its prose step, whose text is returned.
    llm = _RecordingLLM(json_reply="no json here", long_partial=heading)

    summary = _shell(llm).summarize(_SHORT_GERMAN, SUMMARY_TYPE_DETAILED)

    assert summary == heading
    assert llm.calls
    for call in llm.calls:
        for turn in (call["system"], call["user"]):
            assert "without a title" not in turn
            assert "heading line" not in turn
