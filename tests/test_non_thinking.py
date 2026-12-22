# SPDX-License-Identifier: MIT
"""The non-thinking module: the formatter, the render check, the guard and the refusal copy."""

from __future__ import annotations

import ast
import ctypes
import dataclasses
import logging
import multiprocessing
import multiprocessing.context
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast, final, get_args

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
    check_renders,
    refusal_message,
    strip_reasoning,
)
from tests import render_fakes
from tests.gguf_writer import write_model_gguf

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from multiprocessing.connection import Connection
    from multiprocessing.process import BaseProcess

    from docsummarizer.gguf import GgufFacts
    from docsummarizer.non_thinking import ChatFormatModule, Formatter, FormatterFactory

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


def _bound_facts(tmp_path: Path, *templates: str) -> list[GgufFacts]:
    return [
        _facts(tmp_path / f"b{index}.gguf", chat_template=template)
        for index, template in enumerate(templates)
    ]


def _logged(caplog: pytest.LogCaptureFixture, prefix: str) -> list[str]:
    messages = [record.getMessage() for record in caplog.records]
    return [message for message in messages if message.startswith(prefix)]


@pytest.mark.windows
@pytest.mark.parametrize(
    ("shape", "stopped"),
    [("alloc", []), ("loop", ["timeout"]), ("exit", ["process-exited"])],
)
def test_render_child_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    shape: str,
    stopped: list[str],
) -> None:
    """Catches the cap a no-op (the 1 GiB ``alloc`` reads ``ok``), no reply timeout.

    Without the timeout ``loop`` hangs (run that mutation under ``timeout 120``);
    without a fresh render process the trailing ``ok`` row is lost.
    """
    import psutil

    monkeypatch.setattr(non_thinking, "RENDER_TIMEOUT_S", 2.0)
    facts = _bound_facts(tmp_path, f"shape:{shape}", "shape:ok")
    before = cast("int", psutil.Process().memory_info().rss)
    started = time.monotonic()
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        outcomes = check_renders(facts, chat_format=render_fakes)
    elapsed = time.monotonic() - started
    grown = cast("int", psutil.Process().memory_info().rss) - before
    _LOG.info("bounded rows: %d in %.2f s, parent grew %d B", len(outcomes) - 1, elapsed, grown)
    assert outcomes == ["template_error", "ok"]
    assert [m.rsplit(": ", 1)[1] for m in _logged(caplog, "render check stopped")] == stopped
    assert elapsed < non_thinking.RENDER_START_TIMEOUT_S
    assert grown < 64 * 2**20


@pytest.mark.windows
def test_render_check_control_passes_under_cap(tmp_path: Path) -> None:
    facts = _facts(tmp_path / "m.gguf", chat_template="shape:alloc-small")
    assert check_render(facts, chat_format=render_fakes) == "ok"


@pytest.mark.windows
def test_render_check_respawns_after_breach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A breach under the cap leaves the process serving; a hang gets a fresh one."""
    monkeypatch.setattr(non_thinking, "RENDER_TIMEOUT_S", 2.0)
    facts = _bound_facts(tmp_path, "shape:alloc", "shape:closed", "shape:loop", "shape:kwarg-gated")
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        outcomes = check_renders(facts, chat_format=render_fakes)
    assert outcomes == ["template_error", "ok", "template_error", "ok"]
    assert len(_logged(caplog, "render check process ready")) == 2
    assert _logged(caplog, "render check stopped") == ["render check stopped for row 2: timeout"]


def test_render_check_never_renders_in_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a render done in this process: only this process's stand-in raises."""
    monkeypatch.setitem(render_fakes.SHAPES, "shape:ok", render_fakes.SHAPES["shape:raises-always"])
    facts = _facts(tmp_path / "m.gguf", chat_template="shape:ok")
    assert check_render(facts, chat_format=render_fakes) == "ok"


def test_render_check_rejects_unimportable_module(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    unnamed = SimpleNamespace(Jinja2ChatFormatter=render_fakes.Jinja2ChatFormatter)
    facts = [_facts(tmp_path / "m.gguf")]
    with (
        caplog.at_level(logging.INFO, logger="DocSummarizer"),
        pytest.raises(ValueError, match="importable by its name"),
    ):
        _ = check_renders(facts, chat_format=cast("ChatFormatModule", cast("object", unnamed)))
    assert _logged(caplog, "render check process ready") == []


def test_render_check_starts_no_process_without_templates(tmp_path: Path) -> None:
    """Rows without a template need no library, so an unusable one is never touched."""
    facts = [_facts(tmp_path / "m.gguf", chat_template=None)]
    unusable = cast("ChatFormatModule", cast("object", SimpleNamespace()))
    assert check_renders(facts, chat_format=unusable) == ["no_chat_template"]
    assert check_renders([], chat_format=unusable) == []


def _no_cap(budget: int) -> int:
    return budget + 1


def test_render_child_judges_rows_until_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches the process skipping ``ready``, a row's verdict, or the ``None`` stop."""
    monkeypatch.setattr(non_thinking, "_cap_memory", _no_cap)
    parent, child = multiprocessing.Pipe()
    parent.send(_facts(tmp_path / "m.gguf", chat_template="shape:kwarg-gated"))
    parent.send(None)
    non_thinking._render_child(child, render_fakes.__name__, 7)
    assert cast("object", parent.recv()) == ("ready", 8)
    assert cast("object", parent.recv()) == "ok"
    assert not parent.poll()


@pytest.mark.skipif(sys.platform == "win32", reason="there a console's Ctrl-C is no signal")
@pytest.mark.parametrize("when", ["starting", "rendering"])
def test_render_process_ignores_ctrl_c_all_its_life(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    when: str,
) -> None:
    """A terminal's Ctrl-C reaches the render process too; its verdict and its silence hold.

    Catches a process that takes the Ctrl-C while its interpreter starts or
    while it renders: it prints a traceback and dies, and a sound template
    reads as broken.
    """
    template = "shape:ok"
    if when == "starting":
        start = multiprocessing.context.SpawnProcess.start

        def start_then_ctrl_c(process: multiprocessing.context.SpawnProcess) -> None:
            start(process)
            os.kill(cast("int", process.pid), signal.SIGINT)

        monkeypatch.setattr(multiprocessing.context.SpawnProcess, "start", start_then_ctrl_c)
    else:
        template = "shape:ctrl-c"
    facts = _facts(tmp_path / "m.gguf", chat_template=template)
    outcomes = check_renders([facts], chat_format=render_fakes)
    err = capfd.readouterr().err
    _LOG.info("stderr=%r", err)
    assert outcomes == ["ok"]
    assert "Traceback" not in err


# Windows' CREATE_NEW_PROCESS_GROUP, spelled out: the value the system reads.
_NEW_PROCESS_GROUP = 0x200


@pytest.mark.windows
@pytest.mark.skipif(sys.platform != "win32", reason="Windows' process creation flags")
def test_render_process_starts_in_a_new_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the starting thread's process starts in a new process group, which has Ctrl-C off.

    Catches the flag dropped, and a swap no process start goes through any more
    (a CPython that stops looking up ``_winapi.CreateProcess`` by name): either
    way a console's Ctrl-C reaches the render process again. Catches too the
    flag leaking to a process another thread starts meanwhile.
    """
    assert sys.platform == "win32"
    import _winapi

    create = _winapi.CreateProcess
    starter = threading.get_ident()
    started: list[tuple[bool, int]] = []

    def record(*args: object) -> tuple[int, int, int, int]:
        started.append((threading.get_ident() == starter, cast("int", args[5])))
        return create(*cast("non_thinking._CreateProcessArgs", args))

    monkeypatch.setattr(_winapi, "CreateProcess", record)
    spawn = multiprocessing.get_context("spawn")
    with non_thinking._deaf_to_ctrl_c(), ThreadPoolExecutor(max_workers=1) as other:
        process = spawn.Process()
        process.start()
        meanwhile = other.submit(subprocess.run, [sys.executable, "-c", ""], check=True)
        _ = meanwhile.result()
    process.join(timeout=60)
    _LOG.info("process starts (starting thread, flags): %r", started)
    assert process.exitcode == 0
    assert [(mine, flags & _NEW_PROCESS_GROUP) for mine, flags in started] == [
        (True, _NEW_PROCESS_GROUP),
        (False, 0),
    ]


@final
class _StubbornProcess:
    """A process that outlives ``terminate``."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def is_alive(self) -> bool:
        return "kill" not in self.calls

    def terminate(self) -> None:
        self.calls.append("terminate")

    def join(self, timeout: float | None = None) -> None:
        self.calls.append(f"join {timeout}")

    def kill(self) -> None:
        self.calls.append("kill")


@final
class _InterruptedOnce:
    """A connection whose first wait a handled signal ends, as a Windows pipe wait does."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    def poll(self, timeout: float) -> bool:
        self.waits.append(timeout)
        if len(self.waits) == 1:
            raise InterruptedError
        return True

    def recv(self) -> object:
        return ("ready", 1)


def test_exchange_waits_on_through_a_handled_signal() -> None:
    """Catches a wait a Ctrl-C cut short read as a lost process.

    On Windows a pipe wait on the main thread ends with InterruptedError on
    Ctrl-C even when the handler raised nothing; read as an exit, the check
    stops a sound process and calls its template broken.
    """
    conn = _InterruptedOnce()
    reply = non_thinking._exchange(cast("Connection", cast("object", conn)), None, 5.0)
    assert reply == ("ready", 1)
    assert len(conn.waits) == 2
    assert 0 < conn.waits[1] <= 5.0


def test_stop_kills_a_process_that_ignores_terminate() -> None:
    process = _StubbornProcess()
    non_thinking._stop(cast("BaseProcess", cast("object", process)))
    assert process.calls == ["terminate", "join 1", "kill", "join None"]


def test_cap_memory_limits_the_address_space(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a cap that ignores what the process has already mapped."""
    import psutil

    calls: list[tuple[int, tuple[int, int]]] = []

    def setrlimit(kind: int, limits: tuple[int, int]) -> None:
        calls.append((kind, limits))

    monkeypatch.setitem(sys.modules, "resource", SimpleNamespace(RLIMIT_AS=9, setrlimit=setrlimit))
    mapped = cast("int", psutil.Process().memory_info().vms)
    limit = non_thinking._cap_memory(2**20, platform="linux")
    assert calls == [(9, (limit, limit))]
    assert mapped + 2**20 <= limit < mapped + 2**20 + 64 * 2**20


class _CArg(Protocol):
    _obj: ctypes.Structure


def _fake_kernel32(
    calls: list[tuple[str, object]], *, job: int | None = 41, assigned: int = 1
) -> Callable[..., SimpleNamespace]:
    """A ``WinDLL`` stand-in: records each job call and answers as told."""

    def create(attributes: None, name: None) -> int | None:
        calls.append(("create", (attributes, name)))
        return job

    def set_information(handle: int, kind: int, info: object, size: int) -> int:
        limits = cast("non_thinking._JobExtendedLimits", cast("_CArg", info)._obj)
        basic = cast("non_thinking._JobBasicLimits", limits.BasicLimitInformation)
        flags = cast("int", basic.LimitFlags)
        memory = cast("int", limits.ProcessMemoryLimit)
        calls.append(("set", (handle, kind, flags, memory, size == ctypes.sizeof(limits))))
        return 1

    def assign(handle: int, process: int) -> int:
        calls.append(("assign", (handle, process)))
        return assigned

    def current() -> int:
        return -1

    def win_dll(name: str, *, use_last_error: bool) -> SimpleNamespace:
        assert (name, use_last_error) == ("kernel32", True)
        return SimpleNamespace(
            CreateJobObjectW=create,
            SetInformationJobObject=set_information,
            AssignProcessToJobObject=assign,
            GetCurrentProcess=current,
        )

    return win_dll


def _win_error(code: int) -> OSError:
    return OSError(code, "job call failed")


def test_cap_memory_puts_the_process_in_a_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a wrong limit flag or class, a limit not set, or the process not assigned."""
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(ctypes, "WinDLL", _fake_kernel32(calls), raising=False)
    limit = non_thinking._cap_memory(2**20, platform="win32")
    assert calls == [
        ("create", (None, None)),
        ("set", (41, 9, 0x100, limit, True)),
        ("assign", (41, -1)),
    ]


@pytest.mark.parametrize(("job", "assigned"), [(None, 1), (41, 0)])
def test_cap_memory_raises_when_a_job_call_fails(
    monkeypatch: pytest.MonkeyPatch, job: int | None, assigned: int
) -> None:
    calls: list[tuple[str, object]] = []
    fake = _fake_kernel32(calls, job=job, assigned=assigned)
    monkeypatch.setattr(ctypes, "WinDLL", fake, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    monkeypatch.setattr(ctypes, "WinError", _win_error, raising=False)
    with pytest.raises(OSError, match="job call failed"):
        _ = non_thinking._cap_memory(2**20, platform="win32")


# Project-written templates: each lays out every turn, then grows by ``N``.
_TURNS_TEMPLATE = "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}\n{% endfor %}"
_GROWTH: dict[str, tuple[str, int]] = {
    "repeat": ("{{ 'A' * N }}", 2_000_000_000),
    "double": (
        (
            "{% set ns = namespace(s='A') %}{% for _ in range(N) %}{% set ns.s = ns.s ~ ns.s %}"
            "{% endfor %}{{ ns.s }}"
        ),
        64,
    ),
    "center": ("{{ 'A' | center(N) }}", 2_000_000_000),
    "join": ("{{ (['A' * 100000] * N) | join }}", 100_000),
    "nested": (
        (
            "{% for a in range(N) %}{% for b in range(N) %}{% for c in range(N) %}x"
            "{% endfor %}{% endfor %}{% endfor %}"
        ),
        100_000,
    ),
}


@pytest.mark.skipif(sys.platform == "win32", reason="reads POSIX child peak memory")
def test_real_template_bounds(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The installed template sandbox under the cap: every growth refused, every control ``ok``."""
    pytest.importorskip("llama_cpp.llama_chat_format")
    import resource

    installed = sys.modules["llama_cpp.llama_chat_format"]
    chat_format = cast("ChatFormatModule", cast("object", installed))
    verdicts: dict[str, RenderOutcome] = {}
    for name, (growth, big) in _GROWTH.items():
        for size, label in ((big, name), (3, f"{name}-small")):
            template = _TURNS_TEMPLATE + growth.replace("N", str(size))
            facts = _facts(tmp_path / f"{label}.gguf", chat_template=template)
            started = time.monotonic()
            with caplog.at_level(logging.INFO, logger="DocSummarizer"):
                verdicts[label] = check_renders([facts], chat_format=chat_format)[0]
            elapsed = time.monotonic() - started
            _LOG.info("%s: %s in %.2f s", label, verdicts[label], elapsed)
            assert elapsed < non_thinking.RENDER_START_TIMEOUT_S + non_thinking.RENDER_TIMEOUT_S
    caps = [int(m.split("(")[1].split()[0]) for m in _logged(caplog, "render check process ready")]
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    _LOG.info("caps: %s, children's peak: %d B", caps, peak)
    assert verdicts == {
        label: "template_error" if "-" not in label else "ok"
        for name in _GROWTH
        for label in (name, f"{name}-small")
    }
    assert peak <= max(caps)
