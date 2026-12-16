# SPDX-License-Identifier: MIT
"""The summarizer's one ``Llama`` construction: the compute plan and the file's own template.

Each build runs the real render check against ``tests.render_fakes``, in its
own child process, through the stand-in package the selector hands over.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest

from docsummarizer.gguf import IncompatibleModelError
from docsummarizer.hardware import LLAMA_SPLIT_MODE_NONE
from docsummarizer.model_manager import Summarizer, summarizer_factory
from docsummarizer.non_thinking import NonThinkingFormatter
from tests.fake_llama import FakeHandler, cpu_plan, gpu_plan, make_facts, make_record
from tests.render_fakes import SHAPES, Jinja2ChatFormatter, Prompt

if TYPE_CHECKING:
    from pathlib import Path

    from docsummarizer.hardware import ComputePlan
    from tests.fake_llama import FakeLlama, FakeLlamaPackage

_LOG = logging.getLogger(__name__)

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
