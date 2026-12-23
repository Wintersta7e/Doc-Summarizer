# SPDX-License-Identifier: MIT
"""The GGUF header reader, checked against files the format's reference writer made.

Each refusal row names the mutation it catches: dropping the magic check reads
``GGUX`` as a model; dropping the version check accepts version 1; dropping the
type-trait lookup accepts type 4; dropping the tensor-end check reads the
truncated file as a model; dropping the ``general.type`` / ``clip`` / token /
output-tensor checks accepts a projector or a vocabulary-less file; dropping the
context floor accepts 4095; dropping the required-key check reads a header with
no layer count.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.metadata
import logging
import os
import sys
import tomllib
import tracemalloc
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

import gguf
import pytest

from docsummarizer import gguf as reader
from docsummarizer.gguf import (
    _GGML_TRAITS,
    DENSE_ARCHITECTURES,
    MAX_VOCAB,
    N_CTX_FLOOR,
    IncompatibleModelError,
    inspect_gguf,
)
from tests.gguf_writer import Tensor, write_gguf, write_model_gguf

if TYPE_CHECKING:
    from collections.abc import Callable

_LOG = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[1]
_F32, _F16, _Q8_0 = 0, 1, 8
_TOKENS = [f"t{index}" for index in range(16)]
_TIED_OUTPUT: list[Tensor] = [("token_embd.weight", [8, 16], _F32, 512)]
# A cut inside the key/values of a dense fixture, well before its tensor infos.
_HEADER_CUT = 200
# A reader that kept 2**20 decoded tokens would peak far above this.
_WALK_PEAK_LIMIT = 8 * 2**20


def _dense_kv(architecture: str = "qwen3") -> dict[str, object]:
    return {
        "general.architecture": architecture,
        f"{architecture}.block_count": 2,
        f"{architecture}.embedding_length": 8,
        f"{architecture}.attention.head_count": 2,
        "tokenizer.ggml.tokens": _TOKENS,
    }


def _dense(
    path: Path,
    *,
    cut: int = 0,
    magic: bytes = b"GGUF",
    version: int = 3,
    token_count: int | None = None,
) -> Path:
    return write_gguf(
        path,
        kv=_dense_kv(),
        tensors=_TIED_OUTPUT,
        cut=cut,
        magic=magic,
        version=version,
        token_count=token_count,
    )


def _qwen3_tied(path: Path) -> Path:
    return write_gguf(
        path,
        kv={
            "general.architecture": "qwen3",
            "general.name": "Tiny",
            "general.license": "mit",
            "qwen3.block_count": 2,
            "qwen3.context_length": 262144,
            "qwen3.embedding_length": 8,
            "qwen3.attention.head_count": 2,
            "qwen3.attention.head_count_kv": 1,
            "qwen3.attention.key_length": 4,
            "qwen3.attention.value_length": 4,
            "tokenizer.ggml.tokens": _TOKENS,
            "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 3,
            "tokenizer.chat_template": "{{ messages }}",
        },
        tensors=_TIED_OUTPUT,
    )


def _llama_untied(path: Path) -> Path:
    return write_gguf(
        path,
        kv={**_dense_kv("llama"), "llama.block_count": 4, "llama.context_length": 32768},
        tensors=[
            ("token_embd.weight", [32, 16], _F16, 1024),
            ("output.weight", [32, 16], _Q8_0, 544),
        ],
    )


def _qwen35_hybrid(path: Path) -> Path:
    return write_gguf(
        path,
        kv={
            **_dense_kv("qwen35"),
            "qwen35.block_count": 8,
            "qwen35.full_attention_interval": 4,
            "qwen35.attention.head_count_kv": 1,
            "qwen35.ssm.conv_kernel": 4,
            "qwen35.ssm.inner_size": 16,
            "qwen35.ssm.group_count": 2,
            "qwen35.ssm.state_size": 4,
        },
        tensors=_TIED_OUTPUT,
    )


def _mistral3(path: Path) -> Path:
    """The keys a real file of this architecture carries, its long-context scaling included."""
    return write_gguf(
        path,
        kv={
            **_dense_kv("mistral3"),
            "mistral3.context_length": 262144,
            "mistral3.attention.head_count_kv": 1,
            # Not embedding_length // head_count, as in the real files.
            "mistral3.attention.key_length": 6,
            "mistral3.attention.value_length": 6,
            "mistral3.rope.scaling.type": "yarn",
            "mistral3.rope.scaling.factor": 16.0,
            "mistral3.rope.scaling.original_context_length": 16384,
        },
        tensors=_TIED_OUTPUT,
    )


def _no_output_tensor(path: Path) -> Path:
    return write_gguf(path, kv=_dense_kv(), tensors=[("blk.0.attn_q.weight", [8, 8], _F32, 256)])


def _no_block_count(path: Path) -> Path:
    kv = {key: value for key, value in _dense_kv().items() if key != "qwen3.block_count"}
    return write_gguf(path, kv=kv, tensors=_TIED_OUTPUT)


def _no_head_count(path: Path) -> Path:
    kv = {key: value for key, value in _dense_kv().items() if key != "qwen3.attention.head_count"}
    return write_gguf(path, kv=kv, tensors=_TIED_OUTPUT)


def _type_4(path: Path) -> Path:
    return write_gguf(path, kv=_dense_kv("llama"), tensors=[("output.weight", [32, 16], 4, 2048)])


def _cut_in_header(path: Path) -> Path:
    _ = _dense(path)
    with path.open("r+b") as stream:
        _ = stream.truncate(_HEADER_CUT)
    return path


def _aligned_64(path: Path) -> Path:
    return write_gguf(path, kv=_dense_kv("falcon"), tensors=_TIED_OUTPUT, alignment=64)


_DENSE_TIED: dict[str, object] = {
    "architecture": "qwen3",
    "name": "Tiny",
    "license": "mit",
    "n_layer": 2,
    "n_vocab": 16,
    "trained_ctx": 262144,
    "output_tensor_bytes": 512,
    "attention_layers": 2,
    "kv_bytes_per_token_per_layer": 16,
    "recurrent_state_bytes_per_layer": 0,
    "chat_template": "{{ messages }}",
    "bos_token": "t1",
    "eos_token": "t3",
    "eos_token_id": 3,
}

# Each row: a fixture builder and the facts it reads as, or the refusal it raises.
_FIXTURES: dict[str, tuple[Callable[[Path], Path], dict[str, object] | str]] = {
    "dense-tied-qwen3": (_qwen3_tied, _DENSE_TIED),
    "dense-untied-llama": (
        _llama_untied,
        {
            "n_layer": 4,
            "output_tensor_bytes": 544,
            "attention_layers": 4,
            # head_count_kv defaults to head_count, key length to 8 // 2.
            "kv_bytes_per_token_per_layer": 32,
            "recurrent_state_bytes_per_layer": 0,
            "trained_ctx": 32768,
            "eos_token": "",
            "eos_token_id": None,
            "chat_template": None,
            "name": None,
        },
    ),
    "dense-tied-mistral3": (
        _mistral3,
        {
            "architecture": "mistral3",
            "n_layer": 2,
            # The trained length, not the length before scaling.
            "trained_ctx": 262144,
            "attention_layers": 2,
            "kv_bytes_per_token_per_layer": 24,
            "recurrent_state_bytes_per_layer": 0,
        },
    ),
    "hybrid-qwen35": (
        _qwen35_hybrid,
        {
            "n_layer": 8,
            "attention_layers": 2,
            "kv_bytes_per_token_per_layer": 16,
            "recurrent_state_bytes_per_layer": 640,
            "trained_ctx": None,
        },
    ),
    "unmeasured-gemma3": (
        partial(write_model_gguf, architecture="gemma3"),
        {
            "architecture": "gemma3",
            "n_layer": 2,
            "n_vocab": 16,
            "output_tensor_bytes": 512,
            "attention_layers": None,
            "kv_bytes_per_token_per_layer": None,
            "recurrent_state_bytes_per_layer": None,
            "eos_token": "t3",
        },
    ),
    "version-2": (partial(_dense, version=2), {"n_layer": 2}),
    "alignment-64": (_aligned_64, {"n_layer": 2, "output_tensor_bytes": 512}),
    "context-4096": (partial(write_model_gguf, context_length=N_CTX_FLOOR), {"trained_ctx": 4096}),
    "context-absent": (partial(write_model_gguf, context_length=None), {"trained_ctx": None}),
    "three-tokens": (
        partial(write_model_gguf, n_tokens=3),
        {"n_vocab": 3, "eos_token_id": None, "eos_token": ""},
    ),
    "context-4095": (partial(write_model_gguf, context_length=4095), "context_too_short"),
    "mmproj": (partial(write_model_gguf, general_type="mmproj"), "not_a_language_model"),
    "clip": (partial(write_model_gguf, architecture="clip"), "not_a_language_model"),
    "no-token-list": (partial(write_model_gguf, n_tokens=0), "not_a_language_model"),
    "no-output-tensor": (_no_output_tensor, "not_a_language_model"),
    "cut-1-byte": (partial(_dense, cut=1), "incomplete"),
    "cut-in-header": (_cut_in_header, "not_gguf"),
    "magic-GGUX": (partial(_dense, magic=b"GGUX"), "not_gguf"),
    "type-4": (_type_4, "unsupported_format"),
    "version-1": (partial(_dense, version=1), "unsupported_format"),
    "no-block-count": (_no_block_count, "unsupported_format"),
    "no-head-count": (_no_head_count, "unsupported_format"),
}


def _reason(path: Path) -> str:
    with pytest.raises(IncompatibleModelError) as caught:
        _ = inspect_gguf(path)
    return caught.value.reason


@pytest.mark.parametrize("row", list(_FIXTURES))
def test_inspect_gguf_fixtures(row: str, tmp_path: Path) -> None:
    _LOG.info("fixtures: %s", len(_FIXTURES))
    assert _FIXTURES
    build, expected = _FIXTURES[row]
    path = build(tmp_path / "model.gguf")
    if isinstance(expected, str):
        assert _reason(path) == expected
        return
    facts = dataclasses.asdict(inspect_gguf(path))
    assert {name: facts[name] for name in expected} == expected
    assert facts["file_bytes"] == path.stat().st_size


def test_trait_table_matches_reference() -> None:
    """Catches any wrong trait entry, which the fixture rows cannot: they use three types.

    Mutation: Q4_K (12) -> ``(256, 140)``. Id 9 (Q8_1) is left out on purpose:
    the reference says ``(32, 40)``, ggml itself 36 bytes.
    """
    compared = sorted(_GGML_TRAITS)
    _LOG.info("ids compared: %s %s", len(compared), compared)
    assert len(compared) == 31
    for type_id in compared:
        assert _GGML_TRAITS[type_id] == gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(type_id)]
    assert 9 not in _GGML_TRAITS


@pytest.mark.parametrize("count", [2**40, MAX_VOCAB + 1], ids=["2**40", "MAX_VOCAB+1"])
def test_absurd_token_count_refused(count: int, tmp_path: Path) -> None:
    """Fails when the cap runs after the bytes-left bound (2**40 reads not_gguf) or is missing."""
    assert MAX_VOCAB == 2**20
    path = _dense(tmp_path / "model.gguf", token_count=count)
    assert _reason(path) == "unsupported_format"


def test_token_array_walked_not_kept(tmp_path: Path) -> None:
    """A reader that builds the token list peaks above 50 MB (2**20 strings) and fails here."""
    path = write_gguf(
        tmp_path / "big.gguf",
        kv={
            "general.architecture": "qwen3",
            "qwen3.block_count": 2,
            "qwen3.embedding_length": 8,
            "qwen3.attention.head_count": 2,
            "tokenizer.ggml.tokens": [f"w{index}" for index in range(MAX_VOCAB)],
            "tokenizer.ggml.eos_token_id": 3,
        },
        tensors=[("output.weight", [8, 4], _F32, 128)],
    )
    tracemalloc.start()
    try:
        facts = inspect_gguf(path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    _LOG.info("traced peak: %s bytes", peak)
    assert (facts.n_vocab, facts.eos_token) == (2**20, "w3")
    assert peak < _WALK_PEAK_LIMIT


def test_dense_set_is_the_constant(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fails when the reader tests a literal instead of the constant later work extends."""
    assert frozenset({"qwen3", "llama", "mistral3"}) == DENSE_ARCHITECTURES
    monkeypatch.setattr(reader, "DENSE_ARCHITECTURES", DENSE_ARCHITECTURES | {"gemma3"})
    reader._inspect.cache_clear()
    facts = inspect_gguf(write_model_gguf(tmp_path / "model.gguf", architecture="gemma3"))
    assert facts.attention_layers == facts.n_layer
    assert facts.recurrent_state_bytes_per_layer == 0


def test_inspect_gguf_is_memoized(tmp_path: Path) -> None:
    path = write_model_gguf(tmp_path / "model.gguf")
    first = inspect_gguf(path)
    assert inspect_gguf(path) is first
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    again = inspect_gguf(path)
    assert again is not first
    assert again == first


def test_unreadable_is_not_absent(tmp_path: Path) -> None:
    path = tmp_path / "model.gguf"
    path.mkdir()
    # Linux reports a directory as such; Windows refuses it as access denied.
    with pytest.raises((IsADirectoryError, PermissionError)) as caught:
        _ = inspect_gguf(path)
    assert not isinstance(caught.value, IncompatibleModelError)


def test_gguf_imports_stdlib_only() -> None:
    tree = ast.parse((_REPO / "src" / "docsummarizer" / "gguf.py").read_text(encoding="utf-8"))
    modules = [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    ] + [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    _LOG.info("gguf.py imports: %s %s", len(modules), modules)
    assert modules
    outside = [
        name
        for name in modules
        if name.split(".")[0] not in sys.stdlib_module_names and name != "docsummarizer.logger"
    ]
    assert outside == []


def test_gguf_reference_pinned() -> None:
    """A loosened specifier would let the trait test compare against a table nobody checked."""
    project = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))
    extras = cast("dict[str, dict[str, dict[str, list[str]]]]", project)["project"]
    dev = extras["optional-dependencies"]["dev"]
    assert [entry for entry in dev if entry.startswith("gguf")] == ["gguf==0.19.0"]
    assert importlib.metadata.version("gguf") == "0.19.0"
