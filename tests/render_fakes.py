# SPDX-License-Identifier: MIT
"""A stand-in chat-format library: project-written render shapes, keyed ``shape:<name>``.

Its ``Jinja2ChatFormatter`` takes the library's constructor keywords and looks
the template text up in ``SHAPES``: each shape lays a conversation out with
generic role markers and ends on an assistant tail that may leave a reasoning
block open. It is a module, importable by name, so a render check can be handed
it wherever the real library would go.
"""

from __future__ import annotations

import os
import signal
from typing import TYPE_CHECKING, NamedTuple, NoReturn

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

_EVERY_ROLE = frozenset({"system", "user", "assistant"})
_NO_SYSTEM = frozenset({"user", "assistant"})
_NO_USER = frozenset({"system", "assistant"})


def _open(opener: str) -> str:
    return f"[assistant]{opener}\n"


def _closed(opener: str, closer: str) -> str:
    return f"[assistant]{opener}\n\n{closer}\n\n"


_OPEN = _open("<think>")
_CLOSED = _closed("<think>", "</think>")


def _nothing() -> None:
    """No work after the render."""


def _allocate(size: int) -> Callable[[], None]:
    """Work that allocates ``size`` bytes after the render."""

    def allocate() -> None:
        _ = bytearray(size)

    return allocate


def _spin() -> NoReturn:
    """Work that never ends."""
    while True:
        pass


def _exit_process() -> NoReturn:
    """Work that ends the rendering process."""
    os._exit(3)


def _ctrl_c() -> None:
    """Work that gets a Ctrl-C, as a terminal's reaches every process in its group."""
    signal.raise_signal(signal.SIGINT)


class Prompt(NamedTuple):
    """The rendered conversation."""

    prompt: str


class Shape(NamedTuple):
    """How one stand-in template lays a conversation out."""

    thinking_off: str  # The assistant tail when thinking is switched off.
    thinking_on: str  # The tail otherwise.
    shown: frozenset[str] = _EVERY_ROLE  # The roles the template renders.
    rejected: frozenset[str] = frozenset()  # The roles it raises on.
    then: Callable[[], None] = _nothing  # What the template does once laid out.

    def render(self, messages: Sequence[Mapping[str, object]], *, thinking: bool) -> str:
        """Each shown turn as ``[role]content`` on its own line, then the tail.

        Raises:
            ValueError: A turn has a rejected role.
        """
        if any(message.get("role") in self.rejected for message in messages):
            msg = "this template cannot lay out one of the turns"
            raise ValueError(msg)
        turns = "".join(
            f"[{message.get('role')}]{message.get('content')}\n"
            for message in messages
            if message.get("role") in self.shown
        )
        self.then()
        return turns + (self.thinking_on if thinking else self.thinking_off)


SHAPES: dict[str, Shape] = {
    "shape:open-after-kwarg": Shape(_OPEN, _OPEN),
    "shape:closed": Shape(_CLOSED, _CLOSED),
    "shape:ok": Shape(_CLOSED, _CLOSED),
    "shape:kwarg-gated": Shape(_CLOSED, _OPEN),
    "shape:raises-on-system": Shape(_CLOSED, _CLOSED, rejected=frozenset({"system"})),
    "shape:drops-system": Shape(_CLOSED, _CLOSED, shown=_NO_SYSTEM),
    "shape:drops-user": Shape(_CLOSED, _CLOSED, shown=_NO_USER),
    "shape:raises-always": Shape(_CLOSED, _CLOSED, rejected=_EVERY_ROLE),
    "shape:drops-system-open": Shape(_OPEN, _OPEN, shown=_NO_SYSTEM),
    # Templates that turn hostile once the turns are laid out, and a control.
    "shape:alloc": Shape(_CLOSED, _CLOSED, then=_allocate(1 << 30)),
    "shape:alloc-small": Shape(_CLOSED, _CLOSED, then=_allocate(1 << 20)),
    "shape:loop": Shape(_CLOSED, _CLOSED, then=_spin),
    "shape:exit": Shape(_CLOSED, _CLOSED, then=_exit_process),
    "shape:ctrl-c": Shape(_CLOSED, _CLOSED, then=_ctrl_c),
}
# The other reasoning markers, one open and one closed shape each.
for _name, (_opener, _closer) in {
    "thinking": ("<thinking>", "</thinking>"),
    "thought": ("<|begin_of_thought|>", "<|end_of_thought|>"),
    "analysis": ("<|channel|>analysis", "<|end|>"),
}.items():
    SHAPES[f"shape:open-{_name}"] = Shape(_open(_opener), _open(_opener))
    SHAPES[f"shape:closed-{_name}"] = Shape(_closed(_opener, _closer), _closed(_opener, _closer))


class Jinja2ChatFormatter:
    """Renders with the shape its template text names."""

    def __init__(
        self,
        *,
        template: str,
        eos_token: str,
        bos_token: str,
        add_generation_prompt: bool = True,
        stop_token_ids: list[int] | None = None,
    ) -> None:
        """Look the shape up; keep the tokens as the library would.

        Raises:
            KeyError: ``template`` names no shape.
        """
        self.shape: Shape = SHAPES[template]
        self.eos_token: str = eos_token
        self.bos_token: str = bos_token
        self.add_generation_prompt: bool = add_generation_prompt
        self.stop_token_ids: list[int] | None = stop_token_ids

    def __call__(self, *, messages: Sequence[Mapping[str, object]], **kwargs: object) -> Prompt:
        """Render ``messages``; thinking is on unless ``enable_thinking`` is ``False``."""
        thinking = kwargs.get("enable_thinking") is not False
        return Prompt(self.shape.render(messages, thinking=thinking))
