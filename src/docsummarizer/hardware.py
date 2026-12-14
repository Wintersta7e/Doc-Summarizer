# SPDX-License-Identifier: MIT
"""Hardware facts and performance defaults.

Every thread count and GPU layer count the model is built with comes from a
``ComputePlan`` made here, so the loader, the CLI and the dev runner never
compute them separately. Nothing here imports the llama.cpp runtime: a caller
that needs to know whether the runtime can offload passes that fact in.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# llama.cpp's split mode for "the whole model on one device".
LLAMA_SPLIT_MODE_NONE = 0

_ALL_LAYERS = -1
_MIN_DEFAULT_THREADS = 4
_FALLBACK_CPU_COUNT = 8


@dataclass(frozen=True, kw_only=True)
class ComputePlan:
    """How one model load uses the machine.

    Equality and hash cover only what the user asked for (``request``) and the
    session's overrides, never the layer or thread numbers derived from it: a
    reload asked for twice is the same load even when free VRAM moved a layer.

    Attributes:
        device: The GPU the plan places layers on; ``None`` on CPU.
        n_gpu_layers: llama.cpp's ``n_gpu_layers`` (``-1`` all, ``0`` none).
        layers_on_gpu: Layers placed on the GPU, when known.
        layers_total: The model's layer count, when known.
        main_gpu: llama.cpp's ``main_gpu`` (``-1`` on CPU).
        split_mode: llama.cpp's ``split_mode``.
        flash_attn: Whether flash attention is requested.
        n_threads: CPU threads for generation (``0`` = llama.cpp decides).
        n_threads_batch: CPU threads for prompt processing.
        ram_need: Bytes of RAM the load is expected to take, when known.
        reason: Why the plan has this shape, a stable code.
        request: The graphics mode the user asked for.
        guard_suspended: Whether the memory guard is off for this session.
        session_fallback: A fallback chosen for this session, if any.
    """

    device: object | None = field(default=None, compare=False)
    n_gpu_layers: int = field(compare=False)
    layers_on_gpu: int = field(default=0, compare=False)
    layers_total: int = field(default=0, compare=False)
    main_gpu: int = field(compare=False)
    split_mode: int = field(default=LLAMA_SPLIT_MODE_NONE, compare=False)
    flash_attn: bool = field(default=True, compare=False)
    n_threads: int = field(compare=False)
    n_threads_batch: int = field(compare=False)
    ram_need: int = field(default=0, compare=False)
    reason: str = field(compare=False)
    request: str
    guard_suspended: bool = False
    session_fallback: str | None = None


def plan_from_layers(
    n_gpu_layers: int, n_threads: int | None, *, request: str, reason: str
) -> ComputePlan:
    """Build a plan from a known layer count and thread count.

    Args:
        n_gpu_layers: Layers to offload (``-1`` all, ``0`` CPU only).
        n_threads: CPU threads; ``None`` = half the cores, at least four;
            ``0`` = llama.cpp decides.
        request: The graphics mode the user asked for.
        reason: Why the plan has this shape.

    Returns:
        The plan.
    """
    if n_threads is None:
        cores = os.cpu_count() or _FALLBACK_CPU_COUNT
        n_threads = max(_MIN_DEFAULT_THREADS, cores // 2)
    return ComputePlan(
        n_gpu_layers=n_gpu_layers,
        main_gpu=-1 if n_gpu_layers == 0 else 0,
        n_threads=n_threads,
        n_threads_batch=n_threads,
        reason=reason,
        request=request,
    )


def plan_from_request(
    request: str, n_threads: int | None, *, offload_supported: bool
) -> ComputePlan:
    """Map a graphics mode to a plan: every layer on the GPU, or none.

    Args:
        request: ``"off"``, ``"auto"`` or ``"require"``.
        n_threads: CPU threads, as for ``plan_from_layers``.
        offload_supported: Whether the installed runtime can offload to a GPU.

    Returns:
        The plan.

    Raises:
        ValueError: The request is none of the three modes.
    """
    if request == "off":
        return plan_from_layers(0, n_threads, request=request, reason="user_off")
    if request == "require" or (request == "auto" and offload_supported):
        return plan_from_layers(_ALL_LAYERS, n_threads, request=request, reason="gpu_full")
    if request == "auto":
        return plan_from_layers(0, n_threads, request=request, reason="gpu_runtime_unavailable")
    msg = f"unknown graphics mode: {request!r}"
    raise ValueError(msg)
