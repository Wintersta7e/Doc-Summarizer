# SPDX-License-Identifier: MIT
"""The non-thinking module: the formatter, the reasoning-block guard and the refusal copy."""

from __future__ import annotations

import ast
import dataclasses
import logging
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, final

import pytest

from docsummarizer import gguf, non_thinking
from docsummarizer.gguf import inspect_gguf
from docsummarizer.non_thinking import (
    N_CTX_FLOOR,
    REFUSAL_REASONS,
    IncompatibleModelError,
    ThinkingOutputError,
    build_chat_formatter,
    refusal_message,
    strip_reasoning,
)
from tests.gguf_writer import write_model_gguf

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from docsummarizer.gguf import GgufFacts
    from docsummarizer.non_thinking import Formatter, FormatterFactory

_LOG = logging.getLogger(__name__)
_SRC = Path(__file__).resolve().parents[1] / "src" / "docsummarizer"
_EOS = "<eos>"
_TURNS: list[dict[str, str]] = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "U"},
    {"role": "assistant", "content": "A"},
]


def _facts(
    path: Path, *, chat_template: str | None = "shape:closed", eos_token_id: int | None = 2
) -> GgufFacts:
    """Header facts read by the production reader, with fixed special tokens."""
    facts = inspect_gguf(write_model_gguf(path, chat_template=chat_template))
    return dataclasses.replace(facts, eos_token=_EOS, bos_token="", eos_token_id=eos_token_id)


class _Prompt(NamedTuple):
    prompt: str


@final
class _RecordingChatFormat:
    """A chat-format library stand-in that records each build and each render."""

    def __init__(self) -> None:
        self.built: list[dict[str, object]] = []
        self.calls: list[dict[str, object]] = []

    @property
    def Jinja2ChatFormatter(self) -> FormatterFactory:
        """The recording factory."""
        return self._build

    def _build(
        self,
        *,
        template: str,
        eos_token: str,
        bos_token: str,
        stop_token_ids: list[int] | None = None,
    ) -> Formatter:
        self.built.append(
            {
                "template": template,
                "eos_token": eos_token,
                "bos_token": bos_token,
                "stop_token_ids": stop_token_ids,
            }
        )
        return self._render

    def _render(self, *, messages: Sequence[Mapping[str, object]], **kwargs: object) -> _Prompt:
        self.calls.append({"messages": messages, **kwargs})
        return _Prompt("")


def test_formatter_forces_thinking_off(tmp_path: Path) -> None:
    """Catches the ``{"enable_thinking": False, **kwargs}`` order, which a caller overrides."""
    chat_format = _RecordingChatFormat()
    formatter = build_chat_formatter(
        _facts(tmp_path / "m.gguf"), merge_system=False, chat_format=chat_format
    )

    _ = formatter(messages=_TURNS, enable_thinking=True, add_generation_prompt=True)

    assert chat_format.calls[0]["enable_thinking"] is False
    assert chat_format.calls[0]["add_generation_prompt"] is True


def test_formatter_merges_system_turn(tmp_path: Path) -> None:
    facts = _facts(tmp_path / "m.gguf")
    caller = [dict(turn) for turn in _TURNS]
    merging = _RecordingChatFormat()
    formatter = build_chat_formatter(facts, merge_system=True, chat_format=merging)
    assert formatter.merge_system

    _ = formatter(messages=caller)

    assert merging.calls[0]["messages"] == [
        {"role": "user", "content": "S\n\nU"},
        {"role": "assistant", "content": "A"},
    ]
    assert caller == _TURNS

    unchanged: list[list[dict[str, object]]] = [
        [],
        [{"role": "user", "content": "U"}],
        [{"role": "user", "content": "U"}, {"role": "assistant", "content": "A"}],
        [{"role": "system", "content": "S"}, {"role": "assistant", "content": "A"}],
        [{"role": "system", "content": ["S"]}, {"role": "user", "content": "U"}],
    ]
    for messages in unchanged:
        _ = formatter(messages=messages)
        assert merging.calls[-1]["messages"] is messages

    plain = _RecordingChatFormat()
    _ = build_chat_formatter(facts, merge_system=False, chat_format=plain)(messages=caller)
    assert plain.calls[0]["messages"] is caller


def test_formatter_passes_header_tokens(tmp_path: Path) -> None:
    chat_format = _RecordingChatFormat()
    _ = build_chat_formatter(
        _facts(tmp_path / "a.gguf"), merge_system=False, chat_format=chat_format
    )
    _ = build_chat_formatter(
        _facts(tmp_path / "b.gguf", eos_token_id=None), merge_system=False, chat_format=chat_format
    )

    assert chat_format.built == [
        {"template": "shape:closed", "eos_token": _EOS, "bos_token": "", "stop_token_ids": [2]},
        {"template": "shape:closed", "eos_token": _EOS, "bos_token": "", "stop_token_ids": None},
    ]

    refused = _RecordingChatFormat()
    with pytest.raises(IncompatibleModelError) as caught:
        _ = build_chat_formatter(
            _facts(tmp_path / "c.gguf", chat_template=None), merge_system=False, chat_format=refused
        )
    assert caught.value.reason == "no_chat_template"
    assert refused.built == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<think>x</think>A", "A"),
        ("x</think>A", "A"),
        ("  <think>x</think>\n\nA", "A"),
        ("A", "A"),
        ('{"q": "a</think>b"}', '{"q": "a</think>b"}'),
        ("<think>x", None),
        ("<think>x</think>", None),
        ("x</think>", None),
        ("<think>x</think>A <think>y", None),
    ],
)
def test_strip_reasoning_cases(text: str, expected: str | None) -> None:
    """Catches dropping the orphan branch or the ``{`` rule, and stripping more than one block."""
    if expected is None:
        with pytest.raises(ThinkingOutputError):
            _ = strip_reasoning(text)
    else:
        assert strip_reasoning(text) == expected


def test_strip_reasoning_logs_count_not_text(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        assert strip_reasoning("<think>SECRET-7</think>A") == "A"

    messages = [record.getMessage() for record in caplog.records]
    assert sum("(23 chars)" in message for message in messages) == 1
    assert not any("SECRET-7" in message for message in messages)


def test_refusal_message_names_file_and_action() -> None:
    name = "test-model-a.gguf"
    for reason in REFUSAL_REASONS:
        message = refusal_message(reason, name)
        assert name in message, reason
        assert "Pick another model" in message, reason

    known = refusal_message("context_too_short", name, trained_ctx=2048)
    assert "2,048" in known
    assert f"{N_CTX_FLOOR:,}" in known
    unknown = refusal_message("context_too_short", name)
    assert f"fewer than {N_CTX_FLOOR:,} tokens" in unknown

    _LOG.info("refusal reasons: %d", len(REFUSAL_REASONS))
    assert len(REFUSAL_REASONS) == 8


def test_refusal_message_rejects_an_unknown_code() -> None:
    with pytest.raises(KeyError):
        _ = refusal_message("no_such_code", "test-model-a.gguf")


def test_reexports_are_the_gguf_objects() -> None:
    """Catches a second definition, which ``except gguf.IncompatibleModelError`` would miss."""
    assert non_thinking.IncompatibleModelError is gguf.IncompatibleModelError
    assert non_thinking.N_CTX_FLOOR == gguf.N_CTX_FLOOR
    assert "IncompatibleModelError" in non_thinking.__all__
    assert "N_CTX_FLOOR" in non_thinking.__all__

    files = sorted(_SRC.rglob("*.py"))
    _LOG.info("source files walked: %d", len(files))
    assert files
    defined = [
        path.name
        for path in files
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ClassDef) and node.name == "IncompatibleModelError"
    ]
    assert defined == ["gguf.py"]
