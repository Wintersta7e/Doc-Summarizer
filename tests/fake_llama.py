# SPDX-License-Identifier: MIT
"""A stand-in ``llama_cpp`` package, and the model facts, records and plans its tests load with.

``FakeLlamaPackage`` records every call the summarizer makes into it, in
order, on ``events``. Its chat-format library is ``tests.render_fakes`` itself:
the render check's child process re-imports that module by name, so it must
be a real importable module, never a copy.
"""

from __future__ import annotations

import threading
import types
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from docsummarizer import non_thinking
from docsummarizer.gguf import GgufFacts
from docsummarizer.hardware import ComputePlan, GpuDevice
from docsummarizer.model_manager import ModelRecord, Summarizer
from tests import render_fakes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

    from docsummarizer.model_manager import ChatModel

# How long an asynchronous test waits for a load that builds a real summarizer:
# each build starts one render-check child, which may take its whole allowance.
LOAD_WAIT_MS = int((non_thinking.RENDER_START_TIMEOUT_S + 5) * 1000)

REPLY = "A short summary."
# The end-of-sequence marker ``make_facts`` declares.
EOS = "<eos>"


class FakeHandler:
    """What ``chat_formatter_to_chat_completion_handler`` returns: it keeps its formatter."""

    def __init__(self, formatter: object) -> None:
        """Keep ``formatter``."""
        self.formatter: object = formatter


def chat_handler_from(formatter: object) -> FakeHandler:
    """The chat-format library's handler builder, as the parent process calls it."""
    return FakeHandler(formatter)


class AbortCallback:
    """``ggml_abort_callback``: wraps a Python function, or nothing to clear."""

    def __init__(self, fn: Callable[[object], bool] | None = None) -> None:
        """Keep ``fn``."""
        self.fn: Callable[[object], bool] | None = fn


class FakeLlama:
    """``llama_cpp.Llama``: records its options and every call made on it."""

    def __init__(self, package: FakeLlamaPackage, **options: object) -> None:
        """Record the construction with its options."""
        self._events: list[tuple[object, ...]] = package.events
        self.options: dict[str, object] = options
        self.chat_handler: object = options.get("chat_handler")
        self.ctx: object = object()
        self.on_call: Callable[[], None] = lambda: None
        self._events.append(("Llama", options))

    def tokenize(self, text: bytes, *, add_bos: bool = True, special: bool = False) -> list[int]:
        """One token id per byte."""
        del add_bos, special
        return list(text)

    def create_completion(
        self, prompt: list[int], max_tokens: int, **_options: object
    ) -> dict[str, object]:
        """Record a raw completion; answers nothing."""
        self.on_call()
        self._events.append(("completion", prompt, max_tokens))
        return {"choices": [{"text": ""}]}

    def create_chat_completion(
        self, *, messages: Sequence[Mapping[str, str]], stream: bool = False, **_options: object
    ) -> object:
        """Record a chat completion and answer ``REPLY``, streamed when asked."""
        self.on_call()
        self._events.append(("chat", len(messages), stream))
        if stream:
            return self._chunks()
        return {"choices": [{"message": {"content": REPLY}, "finish_reason": "stop"}]}

    @staticmethod
    def _chunks() -> Iterator[dict[str, object]]:
        yield {"choices": [{"delta": {"content": REPLY}, "finish_reason": None}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

    def reset(self) -> None:
        """Record a context reset."""
        self._events.append(("reset",))

    def close(self) -> None:
        """Record the release of the model."""
        self._events.append(("close",))


class FakeLlamaPackage(types.ModuleType):
    """``llama_cpp``: its ``Llama``, its low-level binding and its chat-format library."""

    def __init__(self) -> None:
        """A fresh package with an empty event log."""
        super().__init__("llama_cpp")
        self.events: list[tuple[object, ...]] = []
        self.models: list[FakeLlama] = []
        self.Llama: Callable[..., object] = self._llama
        low = types.ModuleType("llama_cpp.llama_cpp")
        low.__dict__.update(
            llama_set_n_threads=self._set_threads,
            llama_set_abort_callback=self._set_abort_callback,
            ggml_abort_callback=AbortCallback,
        )
        self.llama_cpp: types.ModuleType = low
        self.llama_chat_format: types.ModuleType = render_fakes

    def _llama(self, **options: object) -> FakeLlama:
        model = FakeLlama(self, **options)
        self.models.append(model)
        return model

    def _set_threads(self, ctx: object, n_threads: int, n_threads_batch: int) -> None:
        del ctx
        self.events.append(("set_threads", n_threads, n_threads_batch, threading.get_ident()))

    def _set_abort_callback(self, ctx: object, callback: AbortCallback, user_data: object) -> None:
        del ctx, user_data
        self.events.append(("abort_callback", callback.fn is not None))

    @staticmethod
    def llama_supports_gpu_offload() -> bool:
        """A CPU-only build."""
        return False

    def named(self, name: str) -> list[tuple[object, ...]]:
        """The events of one kind, in order."""
        return [event for event in self.events if event[0] == name]


def make_facts(**overrides: object) -> GgufFacts:
    """A 36-layer dense model's header facts; ``overrides`` replace single fields."""
    facts = GgufFacts(
        architecture="qwen3",
        name=None,
        license=None,
        file_bytes=2_497_281_120,
        n_layer=36,
        n_vocab=151936,
        trained_ctx=262144,
        output_tensor_bytes=319_083_315,
        attention_layers=36,
        kv_bytes_per_token_per_layer=4096,
        recurrent_state_bytes_per_layer=0,
        chat_template="shape:closed",
        bos_token="",
        eos_token=EOS,
        eos_token_id=2,
    )
    return replace(facts, **overrides)


def make_record(path: Path, facts: GgufFacts) -> ModelRecord:
    """A local model file's record with ``facts``."""
    return ModelRecord(
        key=str(path),
        config=None,
        path=path,
        present=True,
        size_bytes=facts.file_bytes,
        name=path.name,
        license=None,
        facts=facts,
        render=None,
        refusal=None,
    )


def cpu_plan(**overrides: object) -> ComputePlan:
    """A CPU plan: no layers offloaded, no main GPU."""
    plan = ComputePlan(
        n_gpu_layers=0,
        main_gpu=-1,
        n_threads=4,
        n_threads_batch=4,
        reason="user_off",
        request="off",
    )
    return replace(plan, **overrides)


def gpu_plan(**overrides: object) -> ComputePlan:
    """A plan with every layer on ``Test GPU A``."""
    device = GpuDevice(
        index=0,
        name="Test GPU A",
        description="",
        kind="discrete",
        vram_total=8 * 2**30,
        vram_free=7 * 2**30,
        device_id=None,
    )
    plan = ComputePlan(
        device=device,
        n_gpu_layers=-1,
        layers_on_gpu=37,
        layers_total=37,
        main_gpu=0,
        n_threads=4,
        n_threads_batch=4,
        reason="gpu_full",
        request="auto",
    )
    return replace(plan, **overrides)


def shell(
    llm: object, n_ctx: int = 8192, *, llama: object | None = None, plan: ComputePlan | None = None
) -> Summarizer:
    """A summarizer around ``llm`` without running ``__init__``: no model, no render check.

    ``llama`` is the package its runtime reaches read (a fresh fake by default);
    ``plan`` defaults to the CPU plan.
    """
    s = object.__new__(Summarizer)
    s.llm = cast("ChatModel", llm)
    s.n_ctx = n_ctx
    s.plan = cpu_plan() if plan is None else plan
    vars(s)["_llama"] = FakeLlamaPackage() if llama is None else llama
    return s
