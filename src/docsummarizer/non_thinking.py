# SPDX-License-Identifier: MIT
"""Keep a model's step-by-step reasoning out of the summaries it writes.

A model file's own chat template lays out every conversation, built from the
file's header and always called with thinking switched off; a template that
rejects a system turn gets it folded into the first user turn. A completion
that opens with a reasoning block loses that block before the text is used, and
a completion that is nothing but reasoning, or leaves a block open, fails
loudly instead of reaching a summary. Before a model loads, its template is
rendered once with sentinel turns: one that still opens a reasoning block, or
cannot lay out the user turn, is refused. A model file the app refuses gets one
plain-language message per reason code, naming the file and the next action.
The model-file error and the context floor are the header reader's own objects,
re-exported here and never defined a second time.

The chat-format library is passed in by the caller, never imported here: the
protocols below are the part of it this module uses.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol, final

from docsummarizer.gguf import N_CTX_FLOOR, IncompatibleModelError
from docsummarizer.logger import log_info

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from docsummarizer.gguf import GgufFacts

__all__ = [
    "N_CTX_FLOOR",
    "REFUSAL_REASONS",
    "ChatFormatModule",
    "ChatPrompt",
    "Formatter",
    "FormatterFactory",
    "IncompatibleModelError",
    "NonThinkingFormatter",
    "RenderOutcome",
    "ThinkingOutputError",
    "build_chat_formatter",
    "check_render",
    "refusal_message",
    "strip_reasoning",
]

_OPEN = "<think>"
_CLOSE = "</think>"
# Every reasoning block a template may open: (opener, closer).
_REASONING_PAIRS = (
    (_OPEN, _CLOSE),
    ("<thinking>", "</thinking>"),
    ("<|begin_of_thought|>", "<|end_of_thought|>"),
    ("<|channel|>analysis", "<|end|>"),
)
# The render check's turns: fixed text, never a document's.
_SYSTEM_SENTINEL = "DS-RENDER-CHECK-SYSTEM-1"
_USER_SENTINEL = "DS-RENDER-CHECK-USER-2"
_CHECK_TURNS = (
    {"role": "system", "content": _SYSTEM_SENTINEL},
    {"role": "user", "content": _USER_SENTINEL},
)
_CONTEXT_TOO_SHORT = "context_too_short"
_NO_CHAT_TEMPLATE = "no_chat_template"
_NEXT_ACTION = "Pick another model or use a catalog model."

# One message per refusal code, in the order the codes are documented.
_REFUSAL_TEXT: dict[str, str] = {
    "not_gguf": "{name} is not a GGUF model file. " + _NEXT_ACTION,
    "unsupported_format": "{name} uses a GGUF format this version cannot read. " + _NEXT_ACTION,
    "incomplete": (
        "{name} is incomplete, as after an interrupted copy or download. " + _NEXT_ACTION
    ),
    "not_a_language_model": (
        "{name} is not a text model, so it cannot write summaries. " + _NEXT_ACTION
    ),
    _NO_CHAT_TEMPLATE: (
        "{name} has no chat template, so it cannot be given instructions. " + _NEXT_ACTION
    ),
    "template_error": "{name}'s chat template cannot lay out a conversation. " + _NEXT_ACTION,
    "opens_reasoning": (
        "{name} keeps its step-by-step reasoning switched on, so its answers would "
        "include it. " + _NEXT_ACTION
    ),
    _CONTEXT_TOO_SHORT: (
        "{name} reads at most {trained_ctx:,} tokens; at least {floor:,} are needed. "
        "Pick another model."
    ),
}
# The short-context message when the file's trained context is not known.
_CONTEXT_UNKNOWN_TEXT = (
    "{name} reads fewer than {floor:,} tokens, the least DocSummarizer needs. Pick another model."
)

REFUSAL_REASONS: tuple[str, ...] = tuple(_REFUSAL_TEXT)


class ThinkingOutputError(Exception):
    """A completion that was only reasoning, or left a reasoning block open."""


def refusal_message(reason: str, file_name: str, *, trained_ctx: int | None = None) -> str:
    """Say why a model file is refused and what to do instead.

    Args:
        reason: One of ``REFUSAL_REASONS``.
        file_name: The refused file's name, shown as is.
        trained_ctx: The file's trained context, when known; only the
            ``context_too_short`` message uses it.

    Returns:
        A message that names the file, the reason in plain words and a next action.

    Raises:
        KeyError: ``reason`` is not a refusal code.
    """
    template = _REFUSAL_TEXT[reason]
    if reason == _CONTEXT_TOO_SHORT and trained_ctx is None:
        template = _CONTEXT_UNKNOWN_TEXT
    return template.format(name=file_name, trained_ctx=trained_ctx, floor=N_CTX_FLOOR)


def _left_open(text: str, opener: str = _OPEN, closer: str = _CLOSE) -> bool:
    """Whether the last ``opener`` in ``text`` has no ``closer`` after it."""
    start = text.rfind(opener)
    return start >= 0 and closer not in text[start + len(opener) :]


def strip_reasoning(text: str) -> str:
    """Remove one leading reasoning block from a completion.

    A text that starts with ``{`` is a JSON answer and is returned unchanged,
    even when a value quotes a closing tag. Otherwise a leading
    ``<think>…</think>`` block, or everything through a ``</think>`` that no
    ``<think>`` precedes, is removed and the rest is left-stripped. A text with
    no block is returned unchanged.

    Args:
        text: The completion's content.

    Returns:
        The completion without its leading reasoning block.

    Raises:
        ThinkingOutputError: The block is never closed, nothing follows it, or
            what follows opens another block it never closes.
    """
    leading = text.lstrip()
    if leading.startswith("{"):
        return text
    if leading.startswith(_OPEN):
        end = leading.find(_CLOSE, len(_OPEN))
        if end < 0:
            msg = "the completion left a reasoning block open"
            raise ThinkingOutputError(msg)
        rest = leading[end + len(_CLOSE) :]
    else:
        end = text.find(_CLOSE)
        if end < 0 or _OPEN in text[:end]:
            return text
        rest = text[end + len(_CLOSE) :]
    result = rest.lstrip()
    if not result:
        msg = "the completion held only reasoning"
        raise ThinkingOutputError(msg)
    if _left_open(result):
        msg = "the completion left a reasoning block open"
        raise ThinkingOutputError(msg)
    log_info(f"stripped a leading reasoning block ({len(text) - len(result)} chars)")
    return result


class ChatPrompt(Protocol):
    """A rendered conversation."""

    @property
    def prompt(self) -> str:
        """The text the model reads."""
        ...


class Formatter(Protocol):
    """A chat template bound to its special tokens."""

    def __call__(self, *, messages: Sequence[Mapping[str, object]], **kwargs: object) -> ChatPrompt:
        """Lay out ``messages``; every other keyword is a template variable."""
        ...


class FormatterFactory(Protocol):
    """Builds a formatter from a template and the tokens the header declares."""

    def __call__(
        self,
        *,
        template: str,
        eos_token: str,
        bos_token: str,
        stop_token_ids: list[int] | None = None,
    ) -> Formatter:
        """A formatter for ``template``."""
        ...


class ChatFormatModule(Protocol):
    """The loaded chat-format library: its template-driven formatter."""

    @property
    def Jinja2ChatFormatter(self) -> FormatterFactory:
        """The formatter class, named as the library names it."""
        ...


def _fold_system_turn(messages: Sequence[Mapping[str, object]]) -> Sequence[Mapping[str, object]]:
    """``[system S, user U, …]`` as ``[user S + blank line + U, …]``; any other shape as is."""
    match messages:
        case [
            {"role": "system", "content": str() as system_text},
            {"role": "user", "content": str() as user_text} as user,
            *rest,
        ]:
            return [{**user, "content": f"{system_text}\n\n{user_text}"}, *rest]
        case _:
            return messages


@final
class NonThinkingFormatter:
    """A chat formatter that always renders with thinking switched off.

    Attributes:
        merge_system: Whether a leading system turn is folded into the first
            user turn, for templates that reject or drop a system turn.
    """

    def __init__(self, base: Formatter, *, merge_system: bool) -> None:
        """Wrap ``base``."""
        self._base: Formatter = base
        self.merge_system: bool = merge_system

    def __call__(self, *, messages: Sequence[Mapping[str, object]], **kwargs: object) -> ChatPrompt:
        """Render through the base formatter; ``enable_thinking`` is always ``False``.

        The caller's list and turns are never changed; a fold builds a new list.
        """
        if self.merge_system:
            messages = _fold_system_turn(messages)
        return self._base(messages=messages, **{**kwargs, "enable_thinking": False})


def build_chat_formatter(
    facts: GgufFacts, *, merge_system: bool, chat_format: ChatFormatModule
) -> NonThinkingFormatter:
    """Build the formatter a model file is checked and served with.

    The template and the special tokens are the ones the file's header
    declares; ``bos_token`` is empty when it declares none.

    Args:
        facts: The model file's header facts.
        merge_system: Whether to fold a system turn into the first user turn.
        chat_format: The loaded chat-format library.

    Returns:
        The non-thinking formatter.

    Raises:
        IncompatibleModelError: ``no_chat_template`` — the header has no template.
    """
    if facts.chat_template is None:
        raise IncompatibleModelError(_NO_CHAT_TEMPLATE)
    eos_id = facts.eos_token_id
    base = chat_format.Jinja2ChatFormatter(
        template=facts.chat_template,
        eos_token=facts.eos_token,
        bos_token=facts.bos_token,
        stop_token_ids=[eos_id] if eos_id is not None else None,
    )
    return NonThinkingFormatter(base, merge_system=merge_system)


RenderOutcome = Literal[
    "ok", "merge_system", "no_chat_template", "template_error", "opens_reasoning"
]


def _render_sentinels(
    facts: GgufFacts, chat_format: ChatFormatModule, *, merge_system: bool
) -> str | None:
    """The sentinel conversation as the template lays it out; ``None`` when that raises.

    A third-party template can fail in any way, out of memory included, and
    every failure is the same verdict, so nothing is logged or re-raised.
    """
    try:
        formatter = build_chat_formatter(facts, merge_system=merge_system, chat_format=chat_format)
        return formatter(messages=_CHECK_TURNS).prompt
    except Exception:
        return None


def _opens_reasoning(prompt: str) -> bool:
    """Whether the text after the first user sentinel ends inside a reasoning block."""
    tail = prompt[prompt.find(_USER_SENTINEL) + len(_USER_SENTINEL) :]
    return any(_left_open(tail, opener, closer) for opener, closer in _REASONING_PAIRS)


def _render_verdict(facts: GgufFacts, chat_format: ChatFormatModule) -> RenderOutcome:
    """Render the sentinel turns as served and judge the result; never raises."""
    if facts.chat_template is None:
        return "no_chat_template"
    prompt = _render_sentinels(facts, chat_format, merge_system=False)
    if prompt is not None:
        if _USER_SENTINEL not in prompt:
            return "template_error"
        if _SYSTEM_SENTINEL in prompt:
            return "opens_reasoning" if _opens_reasoning(prompt) else "ok"
    merged = _render_sentinels(facts, chat_format, merge_system=True)
    if merged is None or _SYSTEM_SENTINEL not in merged or _USER_SENTINEL not in merged:
        return "template_error"
    return "opens_reasoning" if _opens_reasoning(merged) else "merge_system"


def check_render(
    facts: GgufFacts, *, chat_format: ChatFormatModule
) -> Literal["ok", "merge_system"]:
    """Check that a model file's template serves non-thinking summaries.

    The check renders through the same formatter the model is served with: a
    system and a user turn, thinking forced off. A template that drops or
    rejects the system turn passes when the folded turn renders cleanly.

    Args:
        facts: The model file's header facts.
        chat_format: The loaded chat-format library.

    Returns:
        ``ok``, or ``merge_system`` when the system turn must be folded in.

    Raises:
        IncompatibleModelError: ``no_chat_template``, ``template_error`` or
            ``opens_reasoning``.
    """
    outcome = _render_verdict(facts, chat_format)
    if outcome in ("ok", "merge_system"):
        return outcome
    raise IncompatibleModelError(outcome)
