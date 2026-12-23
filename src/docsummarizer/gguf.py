# SPDX-License-Identifier: MIT
"""Read a GGUF model file's header without loading the model.

One stdlib reader of the key/values and tensor infos, never the tensor data
and never the llama.cpp runtime, so it runs anywhere and in CI. Arrays are
walked, never kept: a header that declares a huge token list cannot make a
listing allocate it. A file that is not a loadable language model is refused
with a stable reason code.
"""

from __future__ import annotations

import functools
import math
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, BinaryIO, cast

if TYPE_CHECKING:
    from pathlib import Path

# The shortest trained context the app accepts.
N_CTX_FLOOR = 4096
# A token list longer than this is refused before anything is read from it.
MAX_VOCAB = 2**20
# Dense architectures, every layer full attention, measured on real files.
DENSE_ARCHITECTURES: frozenset[str] = frozenset({"qwen3", "llama", "mistral3"})
_HYBRID_ARCHITECTURE = "qwen35"

# ggml type id -> (elements per block, bytes per block). Id 9 (Q8_1) is left
# out: no model file type uses it and the references disagree on its size.
_GGML_TRAITS: dict[int, tuple[int, int]] = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    15: (256, 292),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    19: (256, 50),
    20: (32, 18),
    21: (256, 110),
    22: (256, 82),
    23: (256, 136),
    24: (1, 1),
    25: (1, 2),
    26: (1, 4),
    27: (1, 8),
    28: (1, 8),
    29: (256, 56),
    30: (1, 2),
    34: (256, 54),
    35: (256, 66),
    39: (32, 17),
}

# The refusal codes.
_NOT_GGUF = "not_gguf"
_UNSUPPORTED = "unsupported_format"
_INCOMPLETE = "incomplete"
_NOT_A_MODEL = "not_a_language_model"
_CONTEXT_TOO_SHORT = "context_too_short"

_MAGIC = b"GGUF"
_VERSIONS = (2, 3)
_DEFAULT_ALIGNMENT = 32
_STRING = 8
_ARRAY = 9
# Fixed-width value types: struct format and width.
_SCALARS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}
_TOKENS = "tokenizer.ggml.tokens"
_OUTPUT_TENSORS = ("output.weight", "token_embd.weight")
# Bytes per f32 recurrent state element.
_F32_BYTES = 4
# K and V are f16 in the cache.
_F16_BYTES = 2


class IncompatibleModelError(Exception):
    """A file the app cannot load as a language model.

    Attributes:
        reason: A stable code: ``not_gguf``, ``unsupported_format``,
            ``incomplete``, ``not_a_language_model`` or ``context_too_short``.
    """

    def __init__(self, reason: str) -> None:
        """Record the reason code."""
        super().__init__(reason)
        self.reason: str = reason


@dataclass(frozen=True)
class GgufFacts:
    """What a model file's header says, for planning, listing and load checks."""

    architecture: str
    name: str | None
    license: str | None
    file_bytes: int
    n_layer: int
    n_vocab: int
    trained_ctx: int | None
    output_tensor_bytes: int
    attention_layers: int | None
    kv_bytes_per_token_per_layer: int | None
    recurrent_state_bytes_per_layer: int | None
    chat_template: str | None
    bos_token: str
    eos_token: str
    eos_token_id: int | None


class _Stream:
    """Bounded reads from an open file; any overrun is ``not_gguf``."""

    def __init__(self, stream: BinaryIO, size: int) -> None:
        self._stream: BinaryIO = stream
        self._size: int = size

    def tell(self) -> int:
        return self._stream.tell()

    def left(self) -> int:
        return self._size - self._stream.tell()

    def seek(self, offset: int) -> None:
        _ = self._stream.seek(offset)

    def take(self, count: int) -> bytes:
        if count > self.left():
            raise IncompatibleModelError(_NOT_GGUF)
        return self._stream.read(count)

    def skip(self, count: int) -> None:
        if count > self.left():
            raise IncompatibleModelError(_NOT_GGUF)
        _ = self._stream.seek(count, 1)

    def scalar(self, value_type: int) -> object:
        fmt, width = _SCALARS[value_type]
        return cast("object", struct.unpack(fmt, self.take(width))[0])

    def u32(self) -> int:
        return cast("int", self.scalar(4))

    def u64(self) -> int:
        return cast("int", self.scalar(10))

    def string(self) -> str:
        return self.take(self.u64()).decode("utf-8", errors="replace")


@dataclass(frozen=True)
class _Tokens:
    offset: int
    count: int


def _skip_array(stream: _Stream, element_type: int, count: int) -> None:
    if element_type in _SCALARS:
        stream.skip(count * _SCALARS[element_type][1])
        return
    if element_type != _STRING or count > stream.left():
        raise IncompatibleModelError(_NOT_GGUF)
    for _ in range(count):
        stream.skip(stream.u64())


def _read_value(stream: _Stream, key: str, value_type: int) -> object:
    if value_type in _SCALARS:
        return stream.scalar(value_type)
    if value_type == _STRING:
        return stream.string()
    if value_type != _ARRAY:
        raise IncompatibleModelError(_NOT_GGUF)
    element_type = stream.u32()
    count = stream.u64()
    if key == _TOKENS and count > MAX_VOCAB:
        raise IncompatibleModelError(_UNSUPPORTED)
    offset = stream.tell()
    _skip_array(stream, element_type, count)
    return _Tokens(offset, count) if element_type == _STRING else None


def _token_at(stream: _Stream, tokens: _Tokens, index: object) -> str:
    if not isinstance(index, int) or not 0 <= index < tokens.count:
        return ""
    stream.seek(tokens.offset)
    for _ in range(index):
        stream.skip(stream.u64())
    return stream.string()


def _tensor_bytes(dims: list[int], ggml_type: int) -> int:
    traits = _GGML_TRAITS.get(ggml_type)
    if traits is None or not dims or dims[0] % traits[0]:
        raise IncompatibleModelError(_UNSUPPORTED)
    block, size = traits
    return math.prod(dims) // block * size


@dataclass(frozen=True)
class _Header:
    kv: dict[str, object]
    tensors: dict[str, tuple[int, int]]  # name -> (offset in data, bytes)
    data_start: int


def _read_header(stream: _Stream) -> _Header:
    if stream.left() < len(_MAGIC) or stream.take(len(_MAGIC)) != _MAGIC:
        raise IncompatibleModelError(_NOT_GGUF)
    if stream.u32() not in _VERSIONS:
        raise IncompatibleModelError(_UNSUPPORTED)
    n_tensors = stream.u64()
    n_kv = stream.u64()
    if n_tensors > stream.left() or n_kv > stream.left():
        raise IncompatibleModelError(_NOT_GGUF)
    kv: dict[str, object] = {}
    for _ in range(n_kv):
        key = stream.string()
        kv[key] = _read_value(stream, key, stream.u32())
    infos: list[tuple[str, list[int], int, int]] = []
    for _ in range(n_tensors):
        name = stream.string()
        n_dims = stream.u32()
        dims = [stream.u64() for _ in range(min(n_dims, stream.left()))]
        infos.append((name, dims, stream.u32(), stream.u64()))
    alignment = kv.get("general.alignment", _DEFAULT_ALIGNMENT)
    if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
        raise IncompatibleModelError(_NOT_GGUF)
    data_start = -(-stream.tell() // alignment) * alignment
    tensors = {name: (offset, _tensor_bytes(dims, kind)) for name, dims, kind, offset in infos}
    return _Header(kv, tensors, data_start)


def _int(kv: dict[str, object], key: str) -> int | None:
    value = kv.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _required(kv: dict[str, object], key: str) -> int:
    value = _int(kv, key)
    if value is None:
        raise IncompatibleModelError(_UNSUPPORTED)
    return value


def _str(kv: dict[str, object], key: str) -> str | None:
    value = kv.get(key)
    return value if isinstance(value, str) else None


def _attention(kv: dict[str, object], arch: str, n_layer: int) -> tuple[int, int, int] | None:
    """``(attention layers, KV bytes per token per layer, recurrent bytes per layer)``."""
    if arch not in DENSE_ARCHITECTURES and arch != _HYBRID_ARCHITECTURE:
        return None
    width = _required(kv, f"{arch}.embedding_length")
    heads = _required(kv, f"{arch}.attention.head_count")
    kv_heads = _int(kv, f"{arch}.attention.head_count_kv") or heads
    key_length = _int(kv, f"{arch}.attention.key_length") or width // heads
    value_length = _int(kv, f"{arch}.attention.value_length") or width // heads
    kv_bytes = kv_heads * (key_length + value_length) * _F16_BYTES
    if arch in DENSE_ARCHITECTURES:
        return n_layer, kv_bytes, 0
    interval = _required(kv, f"{arch}.full_attention_interval")
    conv = _required(kv, f"{arch}.ssm.conv_kernel")
    inner = _required(kv, f"{arch}.ssm.inner_size")
    groups = _required(kv, f"{arch}.ssm.group_count")
    state = _required(kv, f"{arch}.ssm.state_size")
    recurrent = _F32_BYTES * ((conv - 1) * (inner + 2 * groups * state) + state * inner)
    return n_layer // interval, kv_bytes, recurrent


def _facts(stream: _Stream, header: _Header, file_bytes: int) -> GgufFacts:
    kv = header.kv
    if any(
        header.data_start + offset + size > file_bytes for offset, size in header.tensors.values()
    ):
        raise IncompatibleModelError(_INCOMPLETE)
    arch = _str(kv, "general.architecture")
    tokens = kv.get(_TOKENS)
    output = next(
        (header.tensors[name] for name in _OUTPUT_TENSORS if name in header.tensors), None
    )
    if (
        kv.get("general.type") == "mmproj"
        or arch is None
        or arch == "clip"
        or not isinstance(tokens, _Tokens)
        or tokens.count == 0
        or output is None
    ):
        raise IncompatibleModelError(_NOT_A_MODEL)
    n_layer = _required(kv, f"{arch}.block_count")
    derived = _attention(kv, arch, n_layer)
    trained_ctx = _int(kv, f"{arch}.context_length")
    if trained_ctx is not None and trained_ctx < N_CTX_FLOOR:
        raise IncompatibleModelError(_CONTEXT_TOO_SHORT)
    eos_id = _int(kv, "tokenizer.ggml.eos_token_id")
    return GgufFacts(
        architecture=arch,
        name=_str(kv, "general.name"),
        license=_str(kv, "general.license"),
        file_bytes=file_bytes,
        n_layer=n_layer,
        n_vocab=tokens.count,
        trained_ctx=trained_ctx,
        output_tensor_bytes=output[1],
        attention_layers=derived[0] if derived else None,
        kv_bytes_per_token_per_layer=derived[1] if derived else None,
        recurrent_state_bytes_per_layer=derived[2] if derived else None,
        chat_template=_str(kv, "tokenizer.chat_template"),
        bos_token=_token_at(stream, tokens, kv.get("tokenizer.ggml.bos_token_id")),
        eos_token=_token_at(stream, tokens, eos_id),
        eos_token_id=eos_id,
    )


@functools.lru_cache(maxsize=64)
def _inspect(path: Path, file_bytes: int, _mtime_ns: int) -> GgufFacts:
    with path.open("rb") as handle:
        stream = _Stream(handle, file_bytes)
        return _facts(stream, _read_header(stream), file_bytes)


def inspect_gguf(path: Path) -> GgufFacts:
    """Read a model file's header facts, memoized per path, size and modification time.

    Args:
        path: The file; a symlink is followed.

    Returns:
        The facts.

    Raises:
        IncompatibleModelError: The file is not a loadable language model.
        OSError: The file cannot be read; never reported as a refusal.
    """
    stat = path.stat()
    return _inspect(path, stat.st_size, stat.st_mtime_ns)
