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

The check renders its sentinel turns in a separate process capped in memory and
time; the serve-time render runs in this process on the real conversation and
is not bounded by it.

The chat-format library is passed in by the caller, never imported here: the
protocols below are the part of it this module uses.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import multiprocessing
import signal
import sys
import threading
import time
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, cast, final

from docsummarizer.gguf import N_CTX_FLOOR, IncompatibleModelError
from docsummarizer.logger import log_info, log_warning

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence
    from multiprocessing.connection import Connection, PipeConnection
    from multiprocessing.process import BaseProcess

    from docsummarizer.gguf import GgufFacts

    # Windows' process creation call's positional arguments.
    _CreateProcessArgs: TypeAlias = tuple[
        str | None, str | None, object, object, bool, int, dict[str, str], str | None, object
    ]

__all__ = [
    "N_CTX_FLOOR",
    "REFUSAL_REASONS",
    "RENDER_MEMORY_BUDGET_BYTES",
    "RENDER_START_TIMEOUT_S",
    "RENDER_TIMEOUT_S",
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
    "check_renders",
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


# A real template renders a few KB in milliseconds: the budget is far above
# that and far below what a growing string reaches.
RENDER_MEMORY_BUDGET_BYTES = 256 * 2**20
# Per row, once the render process is ready.
RENDER_TIMEOUT_S = 5.0
# Starting the render process: the spawn, the main-module re-import and the
# chat-format library's import.
RENDER_START_TIMEOUT_S = 60.0
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x100


@final
class _JobBasicLimits(ctypes.Structure):
    """Windows' ``JOBOBJECT_BASIC_LIMIT_INFORMATION``."""

    _fields_ = (
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    )


@final
class _JobExtendedLimits(ctypes.Structure):
    """Windows' ``JOBOBJECT_EXTENDED_LIMIT_INFORMATION``."""

    _fields_ = (
        ("BasicLimitInformation", _JobBasicLimits),
        ("IoInfo", ctypes.c_uint64 * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    )


def _limit_job_memory(limit: int) -> None:
    """Put this process in a Windows job that caps its committed memory at ``limit``.

    Raises:
        OSError: A job call failed.
    """
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p)
    kernel32.SetInformationJobObject.restype = ctypes.c_int
    kernel32.SetInformationJobObject.argtypes = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    )
    kernel32.AssignProcessToJobObject.restype = ctypes.c_int
    kernel32.AssignProcessToJobObject.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.GetCurrentProcess.argtypes = ()
    info = _JobExtendedLimits(
        BasicLimitInformation=_JobBasicLimits(LimitFlags=_JOB_OBJECT_LIMIT_PROCESS_MEMORY),
        ProcessMemoryLimit=limit,
    )
    job = cast("int | None", kernel32.CreateJobObjectW(None, None))
    if not job or not cast(
        "int",
        kernel32.SetInformationJobObject(
            job, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)
        ),
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    process = cast("int", kernel32.GetCurrentProcess())
    if not cast("int", kernel32.AssignProcessToJobObject(job, process)):
        raise ctypes.WinError(ctypes.get_last_error())


def _cap_memory(budget: int, *, platform: str = sys.platform) -> int:
    """Cap this process's memory at what it has mapped plus ``budget``; return the cap.

    The trusted imports are mapped before the cap, so the budget bounds the
    render alone.
    """
    import psutil

    limit = cast("int", psutil.Process().memory_info().vms) + budget
    if platform == "win32":
        _limit_job_memory(limit)
    else:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    return limit


def _render_child(conn: Connection | PipeConnection, module_name: str, budget: int) -> None:
    """The render process: import the library, cap memory, then judge each row sent.

    A ``None`` row ends it. It logs nothing; a failure before ``ready`` ends
    the process, which the parent reads as a dead render process.
    """
    module = cast("ChatFormatModule", cast("object", importlib.import_module(module_name)))
    conn.send(("ready", _cap_memory(budget)))
    while (facts := cast("GgufFacts | None", conn.recv())) is not None:
        conn.send(_render_verdict(facts, module))


# Windows' process creation flag for a new process group, which starts with Ctrl-C off.
_CREATE_NEW_PROCESS_GROUP = 0x00000200
# One start at a time swaps Windows' process creation call.
_START_LOCK = threading.Lock()


@contextlib.contextmanager
def _deaf_to_ctrl_c() -> Generator[None, None, None]:
    """Processes this thread starts in the block ignore Ctrl-C all their life.

    A console's Ctrl-C reaches every process attached to it, and a terminal's
    every process in its foreground group, so a render process hit while its
    interpreter starts prints a traceback and dies, and its template reads as
    broken. On Windows they start in a new process group, which has Ctrl-C
    off; elsewhere they inherit SIGINT blocked from this thread, while this
    process's other threads still take it.
    """
    if sys.platform == "win32":
        import _winapi

        create = _winapi.CreateProcess
        starter = threading.get_ident()

        def create_process(*args: object) -> tuple[int, int, int, int]:
            if threading.get_ident() == starter:
                flags = cast("int", args[5]) | _CREATE_NEW_PROCESS_GROUP
                args = (*args[:5], flags, *args[6:])
            return create(*cast("_CreateProcessArgs", args))

        with _START_LOCK:
            _winapi.CreateProcess = create_process
            try:
                yield
            finally:
                _winapi.CreateProcess = create
        return
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        yield
    finally:
        _ = signal.pthread_sigmask(signal.SIG_SETMASK, previous)


_TIMED_OUT = "timeout"
_EXITED = "process-exited"


class _RenderProcessLostError(Exception):
    """The render process timed out or exited; ``kind`` says which."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind: str = kind


def _poll(conn: Connection | PipeConnection, timeout: float) -> bool:
    """``conn.poll(timeout)``, waiting on through a signal handled meanwhile.

    On Windows a Ctrl-C ends a pipe wait on the main thread with
    InterruptedError even when its handler raised nothing.
    """
    deadline = time.monotonic() + timeout
    while True:
        with contextlib.suppress(InterruptedError):
            return conn.poll(max(0.0, deadline - time.monotonic()))


def _exchange(conn: Connection | PipeConnection, message: object, timeout: float) -> object:
    """Send ``message`` unless ``None``, then wait ``timeout`` for the reply.

    Raises:
        _RenderProcessLostError: No reply in time, or the process is gone.
    """
    try:
        if message is not None:
            conn.send(message)
        if not _poll(conn, timeout):
            raise _RenderProcessLostError(_TIMED_OUT)
        return cast("object", conn.recv())
    except (EOFError, OSError) as exc:
        raise _RenderProcessLostError(_EXITED) from exc


def _stop(process: BaseProcess) -> None:
    """End ``process``, by force when asking is not enough."""
    if process.is_alive():
        process.terminate()
        process.join(1)
    if process.is_alive():
        process.kill()
        process.join()


def check_renders(
    facts: Sequence[GgufFacts], *, chat_format: ChatFormatModule
) -> list[RenderOutcome]:
    """Judge each model file's template in a separate, memory- and time-capped process.

    One call starts one render process for all its rows. A row that breaches
    the cap, runs out of time or ends the process gets ``template_error``,
    and a fresh process takes the remaining rows. Rows without a template get
    ``no_chat_template`` and start no process.

    Args:
        facts: The model files' header facts.
        chat_format: The loaded chat-format library, a module the render
            process imports again by its name.

    Returns:
        One verdict per row, in order.

    Raises:
        ValueError: ``chat_format`` is not the module its name imports.
    """
    outcomes: list[RenderOutcome] = ["no_chat_template"] * len(facts)
    pending = [row for row, item in enumerate(facts) if item.chat_template is not None]
    if not pending:
        return outcomes
    name = cast("str | None", getattr(chat_format, "__name__", None))
    if name is None or cast("object", sys.modules.get(name)) is not chat_format:
        msg = "the chat-format library must be a module importable by its name"
        raise ValueError(msg)
    context = multiprocessing.get_context("spawn")
    position = 0
    while position < len(pending):
        conn, child_conn = context.Pipe()
        process = context.Process(
            target=_render_child,
            args=(child_conn, name, RENDER_MEMORY_BUDGET_BYTES),
            daemon=True,
        )
        with _deaf_to_ctrl_c():
            process.start()
        child_conn.close()
        try:
            _, limit = cast("tuple[str, int]", _exchange(conn, None, RENDER_START_TIMEOUT_S))
            log_info(f"render check process ready ({limit} B cap)")
            while position < len(pending):
                row = pending[position]
                outcomes[row] = cast("RenderOutcome", _exchange(conn, facts[row], RENDER_TIMEOUT_S))
                position += 1
            with contextlib.suppress(OSError):
                conn.send(None)
            process.join(RENDER_TIMEOUT_S)
        except _RenderProcessLostError as lost:
            row = pending[position]
            log_warning(f"render check stopped for row {row}: {lost.kind}")
            outcomes[row] = "template_error"
            position += 1
        finally:
            conn.close()
            _stop(process)
    return outcomes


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
    outcome = check_renders([facts], chat_format=chat_format)[0]
    if outcome in ("ok", "merge_system"):
        return outcome
    raise IncompatibleModelError(outcome)
