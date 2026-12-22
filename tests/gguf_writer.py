# SPDX-License-Identifier: MIT
"""GGUF fixture files, written by the format's reference writer.

Every fixture goes through ``gguf.GGUFWriter``, so the app's header reader is
never checked against an encoding its own author wrote. A malformed file is the
reference writer's output with one named byte patch applied after it closed:

- ``magic``: bytes 0-4 replaced;
- ``version``: bytes 4-8 replaced;
- ``token_count``: the ``uint64`` count of ``tokenizer.ggml.tokens`` replaced;
- a tensor of a type id the reference does not register (4, say; its writer
  raises ``KeyError`` for one) is written as F32 with the same byte count, then
  its tensor-info type field is replaced;
- ``cut``: bytes dropped from the end.

``write_model_gguf`` builds a valid dense language-model header and
``install_model`` puts one where the app looks for its default model; later
tests use them instead of writing a second GGUF writer.
"""

from __future__ import annotations

import math
import struct
from typing import TYPE_CHECKING, TypedDict, Unpack, cast

import gguf
import numpy as np

from docsummarizer.model_files import resolve_models_dir
from docsummarizer.model_manager import DEFAULT_MODEL

if TYPE_CHECKING:
    from pathlib import Path

# A tensor: (name, dims with the fastest-varying first, ggml type id, bytes).
Tensor = tuple[str, list[int], int, int]

_F32 = 0
_ALIGNMENT_DEFAULT = 32
_UINT32_LIMIT = 2**32
_TOKENS_KEY = "tokenizer.ggml.tokens"
# A u64 string length, then the key; the value type and the element type follow.
_KEY_LENGTH_BYTES = 8
_ARRAY_HEADER_BYTES = 8
_DIM_BYTES = 8
_N_DIMS_BYTES = 4

# write_model_gguf's shape: 2 layers, 8 wide, 2 heads sharing 1 KV head.
_EMBEDDING = 8
_EOS_ID = 3


def _value_type(value: object) -> tuple[gguf.GGUFValueType, gguf.GGUFValueType | None]:
    if isinstance(value, str):
        return gguf.GGUFValueType.STRING, None
    if isinstance(value, bool):
        return gguf.GGUFValueType.BOOL, None
    if isinstance(value, int):
        wide = value >= _UINT32_LIMIT
        return (gguf.GGUFValueType.UINT64 if wide else gguf.GGUFValueType.UINT32), None
    if isinstance(value, float):
        return gguf.GGUFValueType.FLOAT32, None
    items = cast("list[object]", value)
    sub = gguf.GGUFValueType.STRING if isinstance(items[0], str) else gguf.GGUFValueType.INT32
    return gguf.GGUFValueType.ARRAY, sub


def _registered(ggml_type: int) -> bool:
    return ggml_type in {member.value for member in gguf.GGMLQuantizationType}


def _read_back(path: Path, tensors: list[Tensor]) -> dict[str, int]:
    """Check each tensor as the reference reader sees it; return each field's offset."""
    reader = gguf.GGUFReader(path)
    seen = {
        tensor.name: (
            cast("list[int]", tensor.shape.tolist()),
            int(tensor.tensor_type),
            tensor.n_bytes,
        )
        for tensor in reader.tensors
    }
    offsets = {name: field.offset for name, field in reader.fields.items()}
    offsets |= {f"tensor:{tensor.name}": tensor.field.offset for tensor in reader.tensors}
    del reader  # the memory map must close before a patch rewrites the file
    for name, dims, ggml_type, nbytes in tensors:
        written_type = ggml_type if _registered(ggml_type) else _F32
        if seen.get(name) != (dims, written_type, nbytes):
            msg = f"{name}: written {dims, written_type, nbytes}, read {seen.get(name)}"
            raise ValueError(msg)
    return offsets


def _patch(path: Path, offset: int, data: bytes) -> None:
    with path.open("r+b") as stream:
        _ = stream.seek(offset)
        _ = stream.write(data)


class GgufPatches(TypedDict, total=False):
    """``write_gguf``'s layout options and byte patches, each optional."""

    version: int  # The GGUF version the file claims (default 3).
    magic: bytes  # The file's first four bytes (default ``b"GGUF"``).
    alignment: int  # Data alignment, written as ``general.alignment`` when not 32.
    cut: int  # Bytes dropped from the end.
    token_count: int | None  # A count written over ``tokenizer.ggml.tokens``'s own.


def write_gguf(
    path: Path, *, kv: dict[str, object], tensors: list[Tensor], **patches: Unpack[GgufPatches]
) -> Path:
    """Write a GGUF file through the reference writer, then apply the named patches.

    Args:
        path: Where to write; any name, any suffix.
        kv: Key/values; ``general.architecture`` (a ``str``) is required.
        tensors: ``(name, dims, ggml type, bytes)``; the bytes are the
            caller's, checked against the reference table on read-back.
        **patches: See ``GgufPatches``.

    Returns:
        ``path``.

    Raises:
        ValueError: The reference reader sees a tensor other than the caller's.
    """
    version = patches.get("version", gguf.GGUF_VERSION)
    magic = patches.get("magic", b"GGUF")
    alignment = patches.get("alignment", _ALIGNMENT_DEFAULT)
    cut = patches.get("cut", 0)
    token_count = patches.get("token_count")
    rest = dict(kv)
    architecture = rest.pop("general.architecture")
    assert isinstance(architecture, str)
    writer = gguf.GGUFWriter(path, architecture)
    if alignment != _ALIGNMENT_DEFAULT:
        writer.add_custom_alignment(alignment)
    for key, value in rest.items():
        vtype, sub = _value_type(value)
        writer.add_key_value(key, value, vtype, sub)
    for name, dims, ggml_type, nbytes in tensors:
        rows = math.prod(dims[1:])
        byte_shape = [*reversed(dims[1:]), nbytes // rows]
        quant = gguf.GGMLQuantizationType(ggml_type if _registered(ggml_type) else _F32)
        writer.add_tensor(name, np.zeros(byte_shape, np.uint8), raw_dtype=quant)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    offsets = _read_back(path, tensors)
    for name, dims, ggml_type, _ in tensors:
        if not _registered(ggml_type):
            name_end = offsets[f"tensor:{name}"] + _KEY_LENGTH_BYTES + len(name.encode())
            _patch(
                path,
                name_end + _N_DIMS_BYTES + _DIM_BYTES * len(dims),
                struct.pack("<I", ggml_type),
            )
    if token_count is not None:
        key_end = offsets[_TOKENS_KEY] + _KEY_LENGTH_BYTES + len(_TOKENS_KEY)
        _patch(path, key_end + _ARRAY_HEADER_BYTES, struct.pack("<Q", token_count))
    if version != gguf.GGUF_VERSION:
        _patch(path, 4, struct.pack("<I", version))
    if magic != b"GGUF":
        _patch(path, 0, magic)
    if cut:
        with path.open("r+b") as stream:
            _ = stream.truncate(path.stat().st_size - cut)
    return path


class ModelOptions(TypedDict, total=False):
    """``write_model_gguf``'s options, each optional; ``None`` leaves a key out."""

    architecture: str  # Default "qwen3".
    general_type: str | None  # ``general.type``; default absent.
    context_length: int | None  # Default 262144.
    chat_template: str | None  # Default absent.
    n_tokens: int  # Default 16; token 3 is the end-of-sequence token when present.
    name: str | None  # ``general.name``; default absent.
    license: str | None  # ``general.license``; default absent.


def write_model_gguf(path: Path, **options: Unpack[ModelOptions]) -> Path:
    """Write a valid dense language-model header: 2 layers, ``n_tokens`` tokens, a tied output.

    Args:
        path: Where to write; any name, any suffix.
        **options: See ``ModelOptions``.

    Returns:
        ``path``.
    """
    architecture = options.get("architecture", "qwen3")
    n_tokens = options.get("n_tokens", 16)
    general_type = options.get("general_type")
    context_length = options.get("context_length", 262144)
    chat_template = options.get("chat_template")
    name = options.get("name")
    kv: dict[str, object] = {
        "general.architecture": architecture,
        f"{architecture}.block_count": 2,
        f"{architecture}.embedding_length": _EMBEDDING,
        f"{architecture}.attention.head_count": 2,
        f"{architecture}.attention.head_count_kv": 1,
    }
    optional: dict[str, object | None] = {
        "general.type": general_type,
        "general.name": name,
        "general.license": options.get("license"),
        f"{architecture}.context_length": context_length,
        "tokenizer.chat_template": chat_template,
    }
    kv |= {key: value for key, value in optional.items() if value is not None}
    if n_tokens:
        kv[_TOKENS_KEY] = [f"t{index}" for index in range(n_tokens)]
    if n_tokens > _EOS_ID:
        kv["tokenizer.ggml.eos_token_id"] = _EOS_ID
    rows = max(n_tokens, 1)
    tensors: list[Tensor] = [("token_embd.weight", [_EMBEDDING, rows], _F32, 4 * _EMBEDDING * rows)]
    return write_gguf(path, kv=kv, tensors=tensors)


def install_model() -> Path:
    """Write a valid model header where the app looks for its default model.

    Returns:
        The model's path (under the test's isolated app-data dir).
    """
    return write_model_gguf(resolve_models_dir(None) / DEFAULT_MODEL.filename)
