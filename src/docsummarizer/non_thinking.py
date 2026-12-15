# SPDX-License-Identifier: MIT
"""Keep a model's step-by-step reasoning out of the summaries it writes.

A completion that opens with a reasoning block loses that block before the
text is used, and a completion that is nothing but reasoning, or leaves a block
open, fails loudly instead of reaching a summary. A model file the app refuses
gets one plain-language message per reason code, naming the file and the next
action. The model-file error and the context floor are the header reader's own
objects, re-exported here and never defined a second time.
"""

from __future__ import annotations

from docsummarizer.gguf import N_CTX_FLOOR, IncompatibleModelError
from docsummarizer.logger import log_info

__all__ = [
    "N_CTX_FLOOR",
    "REFUSAL_REASONS",
    "IncompatibleModelError",
    "ThinkingOutputError",
    "refusal_message",
    "strip_reasoning",
]

_OPEN = "<think>"
_CLOSE = "</think>"
_CONTEXT_TOO_SHORT = "context_too_short"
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
    "no_chat_template": (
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


def _left_open(text: str) -> bool:
    """Whether ``text`` holds a ``<think>`` with no ``</think>`` after it."""
    start = text.rfind(_OPEN)
    return start >= 0 and _CLOSE not in text[start:]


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
