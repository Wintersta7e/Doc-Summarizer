# SPDX-License-Identifier: MIT
"""Which language every model call of a request is told to write in.

Documents are written for this file.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, TypedDict, cast

from docsummarizer import language as language_module
from docsummarizer.model_manager import (
    _SUMMARY_INSTRUCTIONS,
    BRIEF_SENTENCES,
    LANGUAGE_AUTO,
    SUMMARY_TYPE_BRIEF,
    SUMMARY_TYPE_DETAILED,
    SUMMARY_TYPE_STRUCTURED,
    ChatModel,
    CreateChatCompletionResponse,
    Summarizer,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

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
_GERMAN = "\n\n".join(
    [f"{_german_paragraph(0)} Die {_SENTINEL} prüft jeden Morgen den Brunnen."]
    + [_german_paragraph(i) for i in range(1, 16)]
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
_JSON_DETAILED_GERMAN = 'Write "lead" and every "text" in German. ' + _CLAUSE
_JSON_STRUCTURED_GERMAN = 'Write every "text" in German. ' + _CLAUSE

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

    def tokenize(self, text: bytes, **_options: bool) -> list[int]:
        return [0] * (len(text) // 3)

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


def _structured_calls(
    summary_type: str, text: str, n_ctx: int, language: str, json_reply: str | None = None
) -> list[_Call]:
    default_reply = _REPLIES.get(summary_type, _DETAILED_REPLY)
    llm = _RecordingLLM(json_reply if json_reply is not None else default_reply)
    _ = _shell(llm, n_ctx).summarize_structured(text, summary_type, language=language)
    return llm.calls


def _prose_calls(summary_type: str, text: str, n_ctx: int, language: str) -> list[_Call]:
    llm = _RecordingLLM()
    _ = _shell(llm, n_ctx).summarize(text, summary_type, language=language)
    return llm.calls


def _directive(call: _Call) -> str:
    """The directive the user turn ends with, after the document."""
    return call["user"].rsplit("\n\n", 1)[-1]


def _count_detector_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Wrap ``detect_language`` with a spy; the returned list grows per call."""
    seen: list[str] = []
    real = language_module.detect_language

    def spy(text: str) -> str | None:
        seen.append(text)
        return real(text)

    monkeypatch.setattr(language_module, "detect_language", spy)
    return seen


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
    runs = [
        _structured_calls(summary_type, text, n_ctx, language)
        for summary_type in (SUMMARY_TYPE_DETAILED, SUMMARY_TYPE_STRUCTURED)
        for text, n_ctx, language in (
            (_SHORT_GERMAN, 8192, "German"),
            (_GERMAN, 2048, "German"),
            (_DIGITS, 2048, "German"),
            (_DIGITS, 2048, LANGUAGE_AUTO),
        )
    ]
    runs.extend(
        _structured_calls(SUMMARY_TYPE_BRIEF, _SHORT_GERMAN, 8192, language)
        for language in ("German", LANGUAGE_AUTO)
    )

    counts = {"json single": 0, "json map": 0, "prose": 0}
    for calls in runs:
        json_calls = [call for call in calls if call["json"]]
        for call in json_calls:
            assert _CLAUSE in call["system"]
            assert call["user"].endswith(_CLAUSE)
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
        for text, n_ctx in ((_SHORT_GERMAN, 8192), (_GERMAN, 2048))
        for call in _prose_calls(summary_type, text, n_ctx, "German")
    ]
    for call in prose:
        assert _PROSE_GERMAN in call["system"]
        assert call["user"].rsplit("\n", 1)[-1] == _PROSE_GERMAN
    checked += len(prose)

    for summary_type, directive in (
        (SUMMARY_TYPE_DETAILED, _JSON_DETAILED_GERMAN),
        (SUMMARY_TYPE_STRUCTURED, _JSON_STRUCTURED_GERMAN),
    ):
        json_calls = [
            call
            for text, n_ctx in ((_SHORT_GERMAN, 8192), (_GERMAN, 2048))
            for call in _structured_calls(summary_type, text, n_ctx, "German")
            if call["json"]
        ]
        for call in json_calls:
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
    assert _directive(swahili_json[0]) == 'Write "lead" and every "text" in Swahili. ' + _CLAUSE
    checked += len(swahili_prose) + len(swahili_json)

    _LOG.info("calls checked: %d", checked)
    assert checked > 0
    assert detected == []
