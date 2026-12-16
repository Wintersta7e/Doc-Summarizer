# SPDX-License-Identifier: MIT
"""The summarizer's one ``Llama`` construction: the compute plan and the file's own template.

Each build runs the real render check against ``tests.render_fakes``, in its
own child process, through the stand-in package the selector hands over.
"""

from __future__ import annotations

import ast
import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from docsummarizer import hardware
from docsummarizer.gguf import IncompatibleModelError
from docsummarizer.hardware import LLAMA_SPLIT_MODE_NONE
from docsummarizer.model_manager import (
    SUMMARY_TYPE_BRIEF,
    SUMMARY_TYPE_STRUCTURED,
    Summarizer,
    summarizer_factory,
)
from docsummarizer.non_thinking import NonThinkingFormatter
from docsummarizer.paths import app_data_dir
from tests.fake_llama import (
    REPLY,
    FakeHandler,
    cpu_plan,
    gpu_plan,
    make_facts,
    make_record,
    shell,
)
from tests.pipeline_fakes import (
    STRUCTURED_CT_REPLY,
    STRUCTURED_REPLY,
    ScriptLLM,
    consolidate,
    long_document,
)
from tests.render_fakes import SHAPES, Jinja2ChatFormatter, Prompt

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from docsummarizer.hardware import ComputePlan
    from docsummarizer.model_manager import StructuredSummary
    from tests.fake_llama import FakeLlama, FakeLlamaPackage
    from tests.pipeline_fakes import Respond

_LOG = logging.getLogger(__name__)

# The warm-up's output budget: one token from the prompt, then one decode step.
_WARM_UP_MAX_TOKENS = 2
# llama.cpp's default batch: a prompt runs as full batches of this size, then a tail.
_BATCH = 512
_THREADS = 6
_TEXT = "The river mill ground barley all week."
# Small enough that ``long_document`` is cut into several parts.
_MULTI_PART_N_CTX = 4096

_SYSTEM = "SYSTEM-TURN"
_USER = "USER-TURN"
_MESSAGES = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": _USER}]
_CLOSED_TAIL = "[assistant]<think>\n\n</think>\n\n"


def _build(tmp_path: Path, plan: ComputePlan, **facts: object) -> Summarizer:
    return summarizer_factory(make_record(tmp_path / "m.gguf", make_facts(**facts)), plan, 8192)


def _model(package: FakeLlamaPackage) -> FakeLlama:
    (model,) = package.models
    return model


def _formatter(package: FakeLlamaPackage) -> NonThinkingFormatter:
    handler = _model(package).chat_handler
    assert isinstance(handler, FakeHandler)
    assert isinstance(handler.formatter, NonThinkingFormatter)
    return handler.formatter


def _prompt(formatter: NonThinkingFormatter) -> str:
    rendered = formatter(messages=_MESSAGES, enable_thinking=True)
    assert isinstance(rendered, Prompt)
    _LOG.info("rendered: %r", rendered.prompt)
    return rendered.prompt


def test_formatter_wiring_through_init(fake_llama: FakeLlamaPackage, tmp_path: Path) -> None:
    """The model is served through the file's own template, with thinking off.

    Catches a dropped ``chat_handler=``, a render check moved after ``Llama(``,
    ``merge_system`` not passed, and a fake chat-format object the render
    check's child process cannot import.
    """
    # (a) A template that opens a reasoning block unless told not to: thinking stays off.
    _ = _build(tmp_path, cpu_plan(), chat_template="shape:kwarg-gated")
    formatter = _formatter(fake_llama)
    assert formatter.merge_system is False
    assert _prompt(formatter).endswith(_CLOSED_TAIL)

    # (b) A template that rejects a system turn: the turn is folded into the user's.
    fake_llama.models.clear()
    _ = _build(tmp_path, cpu_plan(), chat_template="shape:raises-on-system")
    formatter = _formatter(fake_llama)
    assert formatter.merge_system is True
    prompt = _prompt(formatter)
    assert f"{_SYSTEM}\n\n{_USER}" in prompt
    assert "[system]" not in prompt

    # (c) The handler handed to ``Llama`` serves the file's template and tokens.
    base = formatter._base
    assert isinstance(base, Jinja2ChatFormatter)
    assert base.shape is SHAPES["shape:raises-on-system"]
    assert (base.eos_token, base.bos_token, base.stop_token_ids) == ("<eos>", "", [2])

    # (d) No template, or one that opens reasoning anyway: refused before any weights load.
    fake_llama.models.clear()
    for template, reason in (
        (None, "no_chat_template"),
        ("shape:open-after-kwarg", "opens_reasoning"),
    ):
        with pytest.raises(IncompatibleModelError) as refused:
            _ = _build(tmp_path, cpu_plan(), chat_template=template)
        assert refused.value.reason == reason
        assert fake_llama.models == []


@pytest.mark.parametrize("plan", [cpu_plan(), gpu_plan()], ids=["cpu", "gpu"])
def test_llama_receives_every_plan_field(
    fake_llama: FakeLlamaPackage,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    plan: ComputePlan,
) -> None:
    """Every placement number ``Llama`` takes comes from the plan, none computed here.

    Catches a dropped ``main_gpu`` / ``split_mode`` / ``flash_attn``, and a
    computed thread default.
    """
    caplog.set_level(logging.INFO, logger="DocSummarizer")
    summarizer = _build(tmp_path, plan)

    options = _model(fake_llama).options
    _LOG.info("Llama options: %s", sorted(options))
    assert options["n_ctx"] == 8192
    assert options["n_threads"] == plan.n_threads
    assert options["n_threads_batch"] == plan.n_threads_batch
    assert options["n_gpu_layers"] == plan.n_gpu_layers
    assert options["main_gpu"] == plan.main_gpu
    assert options["split_mode"] == LLAMA_SPLIT_MODE_NONE == 0
    assert options["flash_attn"] is True
    if plan.device is None:
        triple = (options["n_gpu_layers"], options["split_mode"], options["main_gpu"])
        assert triple == (0, 0, -1)
    assert summarizer.plan is plan
    assert "GPU offload enabled" not in caplog.text


def _kinds(package: FakeLlamaPackage) -> list[object]:
    return [event[0] for event in package.events]


def _load(package: FakeLlamaPackage, tmp_path: Path, plan: ComputePlan) -> Summarizer:
    loaded = hardware.build_summarizer(
        summarizer_factory,
        make_record(tmp_path / "m.gguf", make_facts()),
        n_ctx=8192,
        plan=plan,
        allow_fallback=False,
        on_preparing=lambda: package.events.append(("preparing",)),
        plan_cpu=cpu_plan,
        ceiling=None,
    )
    return loaded.summarizer


def _batches(length: int) -> list[int]:
    """The batch sizes a prompt of ``length`` tokens runs as."""
    full, tail = divmod(length, _BATCH)
    return [_BATCH] * full + ([tail] if tail else [])


def test_gpu_build_warms_up_every_batch_shape(fake_llama: FakeLlamaPackage, tmp_path: Path) -> None:
    """A GPU build announces the warm-up, then runs fixed prompts covering every batch shape.

    A GPU compiles a kernel the first time a batch of a new size class runs; a
    shape the warm-up skips is compiled inside the first summary instead
    (measured on a cold shader cache: a 1,096-token prompt at 533 tok/s against
    6,369 warm). Catches a warm-up with no second full batch (attention past
    the first batch), no tail in the large, medium or small class, a missing
    2-8-token batch (each size has its own kernel), no decode step, a context
    left uncleared between prompts, a warm-up before ``on_preparing``, and
    prompts that are not the same fixed text on every build.
    """
    builds: list[list[list[int]]] = []
    for _ in range(2):
        fake_llama.events.clear()
        _ = _load(fake_llama, tmp_path, gpu_plan())
        kinds = _kinds(fake_llama)
        assert kinds[:2] == ["Llama", "preparing"]
        calls = kinds[2:]
        assert calls
        assert calls == ["completion", "reset"] * (len(calls) // 2)
        prompts: list[list[int]] = []
        for _, prompt, max_tokens in fake_llama.named("completion"):
            assert isinstance(prompt, list)
            assert max_tokens == _WARM_UP_MAX_TOKENS
            prompts.append(cast("list[int]", prompt))
        builds.append(prompts)
    assert builds[0] == builds[1]

    lengths = [len(prompt) for prompt in builds[0]]
    sizes = {size for length in lengths for size in _batches(length)}
    assert any(length > 2 * _BATCH for length in lengths)
    assert _BATCH in sizes
    assert sizes & set(range(65, 129))
    assert sizes & set(range(33, 65))
    assert sizes & set(range(9, 33))
    assert set(range(2, 9)) <= sizes


def test_cpu_build_never_warms(fake_llama: FakeLlamaPackage, tmp_path: Path) -> None:
    """A CPU build has no kernels to compile: no preparing notice, no completion, no reset.

    Catches a warm-up run on every build, whatever the device.
    """
    summarizer = _load(fake_llama, tmp_path, cpu_plan())
    assert _kinds(fake_llama) == ["Llama"]

    summarizer.close()
    with pytest.raises(RuntimeError, match="closed"):
        summarizer.warm_up()


def test_set_threads_applies_at_next_request(fake_llama: FakeLlamaPackage, tmp_path: Path) -> None:
    """A thread change is set once, by the thread running the next request, before its first call.

    Catches a set-threads call on the calling thread, one after the first
    completion, and one repeated on every later request.
    """
    summarizer = _build(tmp_path, cpu_plan())
    summarizer.set_threads(_THREADS)
    assert fake_llama.named("set_threads") == []

    results: list[str] = []
    worker = threading.Thread(
        target=lambda: results.append(summarizer.summarize(_TEXT, SUMMARY_TYPE_BRIEF))
    )
    worker.start()
    worker.join()
    assert results == [REPLY]
    kinds = _kinds(fake_llama)
    assert kinds.index("set_threads") < kinds.index("chat")
    ((_, n, n_batch, ident),) = fake_llama.named("set_threads")
    assert (n, n_batch) == (_THREADS, _THREADS)
    assert ident == worker.ident
    assert ident != threading.get_ident()

    _ = summarizer.summarize(_TEXT, SUMMARY_TYPE_BRIEF)
    assert len(fake_llama.named("set_threads")) == 1


def test_set_threads_without_the_binding_warns_once(
    fake_llama: FakeLlamaPackage, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A build that cannot change threads live says so once, and the request still runs.

    Catches a crash on such a build, and a pending count never cleared, which
    would warn on every request.
    """
    summarizer = _build(tmp_path, cpu_plan())
    delattr(fake_llama.llama_cpp, "llama_set_n_threads")
    summarizer.set_threads(_THREADS)
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        for _ in range(2):
            assert summarizer.summarize(_TEXT, SUMMARY_TYPE_BRIEF) == REPLY
    assert caplog.text.count(f"threads not set to {_THREADS}") == 1
    assert "threads set to" not in caplog.text


def _markers() -> list[Path]:
    return sorted(app_data_dir("config").glob("gpu-inflight-*.json"))


def _structured(respond: Respond, plan: ComputePlan) -> StructuredSummary:
    summarizer = shell(ScriptLLM(respond), _MULTI_PART_N_CTX, plan=plan)
    return summarizer.summarize_structured(long_document(), SUMMARY_TYPE_STRUCTURED)


def test_gpu_request_leaves_no_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A GPU request holds one crash marker across all its model calls, then removes it.

    Catches a guard per model call (one marker written per call), a missing
    guard (a call that sees no marker), and a CPU request that writes one.
    """
    written: list[str] = []
    write = hardware.write_json_atomic

    def spy(path: Path, payload: Mapping[str, object]) -> None:
        written.append(path.name)
        write(path, payload)

    monkeypatch.setattr(hardware, "write_json_atomic", spy)
    seen: list[int] = []
    respond = consolidate(STRUCTURED_REPLY, STRUCTURED_CT_REPLY)

    def counting(
        index: int, messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]
    ) -> str:
        seen.append(len(_markers()))
        return respond(index, messages, kwargs)

    for plan, markers in ((gpu_plan(), 1), (cpu_plan(), 0)):
        seen.clear()
        written.clear()
        result = _structured(counting, plan)
        assert result.parts_total > 1
        assert len(seen) > result.parts_total
        assert set(seen) == {markers}
        assert len(written) == markers
        assert _markers() == []


@pytest.mark.parametrize("plan", [cpu_plan(), gpu_plan()], ids=["cpu", "gpu"])
def test_gpu_fatal_part_error_fails_request(plan: ComputePlan) -> None:
    """A fatal decode error in one part fails the request; a full context fails only that part.

    Catches a fatal error counted as one failed part (the request goes on
    feeding a dead context), and every decode error re-raised.
    """
    respond = consolidate(STRUCTURED_REPLY, STRUCTURED_CT_REPLY)

    def failing_second_part(code: int) -> Respond:
        def answer(
            index: int, messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]
        ) -> str:
            if index == 1:
                msg = f"llama_decode returned {code}"
                raise RuntimeError(msg)
            return respond(index, messages, kwargs)

        return answer

    with pytest.raises(RuntimeError, match="llama_decode returned -3"):
        _ = _structured(failing_second_part(-3), plan)
    assert _markers() == []

    result = _structured(failing_second_part(1), plan)
    assert (result.parts_failed, result.degraded_reason) == (1, None)


_SRC = Path(__file__).resolve().parents[1] / "src" / "docsummarizer"
_FACTORY_NAMES = frozenset({"factory", "_factory", "summarizer_factory"})
# The build sequence: the one place a summarizer factory is called.
_BUILD_SEQUENCE = frozenset({"build_summarizer", "_build_cpu"})


def _call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else None


def _build_wrappers(scope: ast.AST) -> frozenset[str]:
    """Names ``scope`` passes as ``build_summarizer``'s first argument."""
    return frozenset(
        node.args[0].id
        for node in ast.walk(scope)
        if isinstance(node, ast.Call)
        and _call_name(node) == "build_summarizer"
        and node.args
        and isinstance(node.args[0], ast.Name)
    )


def _scanned_calls(tree: ast.Module) -> list[tuple[str, int, tuple[str, ...], bool]]:
    """Each ``Llama`` or factory call: name, line, enclosing defs, whether a wrapper holds it.

    A wrapper is a nested def its enclosing def passes to ``build_summarizer``.
    """
    found: list[tuple[str, int, tuple[str, ...], bool]] = []
    watched = {"Llama", *_FACTORY_NAMES}

    def walk(
        node: ast.AST, owners: tuple[str, ...], wrappers: frozenset[str], *, wrapped: bool
    ) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                inner = wrapped or child.name in wrappers
                walk(child, (*owners, child.name), _build_wrappers(child), wrapped=inner)
                continue
            if isinstance(child, ast.Call) and _call_name(child) in watched:
                found.append((str(_call_name(child)), child.lineno, owners, wrapped))
            walk(child, owners, wrappers, wrapped=wrapped)

    walk(tree, (), frozenset(), wrapped=False)
    return found


def test_one_llama_scan() -> None:
    """One ``Llama(`` call, in ``Summarizer.__init__``; no factory call outside the build.

    Exempt: hardware's build sequence itself, a nested def handed to
    ``build_summarizer`` as its factory, and the CLI's own load path, which
    is reported as pending. Mutation caught: a second construction site; a
    bridge path calling the factory directly.
    """
    files = sorted(_SRC.rglob("*.py"))
    _LOG.info("files scanned: %d", len(files))
    assert files, "no source files found to scan"
    llamas: list[tuple[str, str]] = []
    offenders: list[str] = []
    pending = 0
    for path in files:
        rel = path.relative_to(_SRC).as_posix()
        for name, line, owners, wrapped in _scanned_calls(ast.parse(path.read_text("utf-8"))):
            if name == "Llama":
                llamas.append((f"{rel}:{line}", ".".join(owners)))
            elif rel == "cli.py":
                pending += 1
            elif not wrapped and not (rel == "hardware.py" and _BUILD_SEQUENCE & set(owners)):
                offenders.append(f"{rel}:{line}")
    _LOG.info("Llama calls: %s", llamas)
    _LOG.info("pending (CLI load path): %d hits", pending)
    _LOG.info("factory calls outside the build: %s", offenders)
    assert [owner for _, owner in llamas] == ["Summarizer.__init__"]
    assert offenders == []
