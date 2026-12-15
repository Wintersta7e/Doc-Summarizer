# SPDX-License-Identifier: MIT
"""The non-thinking module: the reasoning-block guard and the refusal copy."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

import pytest

from docsummarizer import gguf, non_thinking
from docsummarizer.non_thinking import (
    N_CTX_FLOOR,
    REFUSAL_REASONS,
    ThinkingOutputError,
    refusal_message,
    strip_reasoning,
)

_LOG = logging.getLogger(__name__)
_SRC = Path(__file__).resolve().parents[1] / "src" / "docsummarizer"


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
