# SPDX-License-Identifier: MIT
"""The non-thinking module: the formatter, the render check, the guard and the refusal copy."""

from __future__ import annotations

import ast
import dataclasses
import logging
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast, final, get_args

import pytest

from docsummarizer import gguf, non_thinking
from docsummarizer.gguf import inspect_gguf
from docsummarizer.non_thinking import (
    N_CTX_FLOOR,
    REFUSAL_REASONS,
    IncompatibleModelError,
    RenderOutcome,
    ThinkingOutputError,
    build_chat_formatter,
    check_render,
    refusal_message,
    strip_reasoning,
)
from tests import render_fakes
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


# Each stand-in template shape and the verdict the render check gives it.
_SHAPE_VERDICTS: list[tuple[str | None, RenderOutcome]] = [
    ("shape:open-after-kwarg", "opens_reasoning"),
    ("shape:closed", "ok"),
    ("shape:kwarg-gated", "ok"),
    ("shape:raises-on-system", "merge_system"),
    ("shape:drops-system", "merge_system"),
    (None, "no_chat_template"),
]


def test_render_check_shapes(tmp_path: Path) -> None:
    """Catches the open-block test answering no, a missing merge retry, an unforced kwarg.

    Each turns one verdict: ``open-after-kwarg`` reads ``ok``; ``raises-on-system``
    and ``drops-system`` stop at ``template_error`` or ``ok``; ``kwarg-gated``
    reads ``opens_reasoning``.
    """
    for index, (template, expected) in enumerate(_SHAPE_VERDICTS):
        facts = _facts(tmp_path / f"m{index}.gguf", chat_template=template)
        assert non_thinking._render_verdict(facts, render_fakes) == expected, template
        if expected in {"ok", "merge_system"}:
            assert check_render(facts, chat_format=render_fakes) == expected
        else:
            with pytest.raises(IncompatibleModelError) as caught:
                _ = check_render(facts, chat_format=render_fakes)
            assert caught.value.reason == expected

    _LOG.info("render shapes: %d", len(_SHAPE_VERDICTS))
    assert len(_SHAPE_VERDICTS) == 6


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ("shape:drops-user", "template_error"),
        ("shape:raises-always", "template_error"),
        ("shape:no-such-shape", "template_error"),
        ("shape:drops-system-open", "opens_reasoning"),
        ("shape:open-thinking", "opens_reasoning"),
        ("shape:closed-thinking", "ok"),
        ("shape:open-thought", "opens_reasoning"),
        ("shape:closed-thought", "ok"),
        ("shape:open-analysis", "opens_reasoning"),
        ("shape:closed-analysis", "ok"),
    ],
)
def test_render_check_edges(tmp_path: Path, template: str, expected: RenderOutcome) -> None:
    facts = _facts(tmp_path / "m.gguf", chat_template=template)
    assert non_thinking._render_verdict(facts, render_fakes) == expected


def _raised_reasons(tree: ast.Module) -> list[str]:
    """Each ``IncompatibleModelError`` argument that is a string or a module string constant."""
    constants: dict[str, str] = {}
    for statement in tree.body:
        if not isinstance(statement, ast.Assign | ast.AnnAssign):
            continue
        value = statement.value
        if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
            continue
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        constants |= {target.id: value.value for target in targets if isinstance(target, ast.Name)}
    reasons: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        named = (isinstance(func, ast.Name) and func.id == "IncompatibleModelError") or (
            isinstance(func, ast.Attribute) and func.attr == "IncompatibleModelError"
        )
        argument = node.args[0]
        if named and isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            reasons.append(argument.value)
        elif named and isinstance(argument, ast.Name) and argument.id in constants:
            reasons.append(constants[argument.id])
    return reasons


def test_every_raised_reason_has_copy() -> None:
    """Catches a new refusal code raised or returned without copy."""
    raised = {
        path.name: _raised_reasons(ast.parse(path.read_text(encoding="utf-8")))
        for path in sorted(_SRC.rglob("*.py"))
    }
    reasons = [reason for found in raised.values() for reason in found]
    files = [name for name, found in raised.items() if found]
    outcomes = cast("tuple[str, ...]", get_args(RenderOutcome))
    refusals = [outcome for outcome in outcomes if outcome not in {"ok", "merge_system"}]
    _LOG.info(
        "raised reason literals: %d in %d files, render refusals: %d",
        len(reasons),
        len(files),
        len(refusals),
    )
    assert reasons
    assert refusals
    assert sorted({*reasons, *refusals} - set(REFUSAL_REASONS)) == []
