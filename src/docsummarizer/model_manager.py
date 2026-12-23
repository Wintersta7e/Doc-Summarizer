# SPDX-License-Identifier: MIT
"""Load and run the local LLM."""

import ctypes
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from typing import (
    Concatenate,
    Literal,
    NamedTuple,
    NotRequired,
    ParamSpec,
    Protocol,
    TypedDict,
    TypeVar,
    cast,
    final,
    get_args,
    overload,
)

from docsummarizer import language as _language_detection
from docsummarizer import native
from docsummarizer.gguf import N_CTX_FLOOR, GgufFacts, IncompatibleModelError, inspect_gguf
from docsummarizer.hardware import (
    LLAMA_SPLIT_MODE_NONE,
    ComputePlan,
    gpu_call_guard,
    is_gpu_fatal_decode,
)
from docsummarizer.logger import (
    get_logger,
    get_memory_usage_mb,
    log_debug,
    log_info,
    log_warning,
)
from docsummarizer.non_thinking import (
    ChatFormatModule,
    NonThinkingFormatter,
    build_chat_formatter,
    check_render,
    strip_reasoning,
)
from docsummarizer.provenance import SourceSpan, locate_quote, split_sentences

# Supported summary types. Kept as module-level string constants (rather than
# enum.StrEnum, which requires Python 3.11+) so callers can keep passing plain
# strings without an extra import.
SUMMARY_TYPE_BRIEF = "brief"
SUMMARY_TYPE_DETAILED = "detailed"
SUMMARY_TYPE_STRUCTURED = "structured"
SUMMARY_TYPES = (SUMMARY_TYPE_BRIEF, SUMMARY_TYPE_DETAILED, SUMMARY_TYPE_STRUCTURED)


class ChatCompletionResponseMessage(TypedDict):
    """The answer of a blocking completion."""

    role: str
    content: str | None


class ChatCompletionResponseChoice(TypedDict):
    """One choice of a blocking completion."""

    message: ChatCompletionResponseMessage
    finish_reason: str | None


class CompletionUsage(TypedDict):
    """The token counts llama-cpp reports for a blocking completion."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CreateChatCompletionResponse(TypedDict):
    """The fields of llama-cpp's blocking completion response that callers read."""

    choices: list[ChatCompletionResponseChoice]
    usage: NotRequired[CompletionUsage | None]


class ChatCompletionStreamResponseDelta(TypedDict, total=False):
    """The text a streamed chunk adds."""

    role: str
    content: str | None


class ChatCompletionStreamResponseChoice(TypedDict):
    """One choice of a streamed chunk."""

    delta: ChatCompletionStreamResponseDelta
    finish_reason: str | None


class CreateChatCompletionStreamResponse(TypedDict):
    """The fields of llama-cpp's streamed completion chunk that callers read."""

    choices: list[ChatCompletionStreamResponseChoice]


class ChatModel(Protocol):
    """The part of ``llama_cpp.Llama`` the summarizer calls; the eval runner wraps it."""

    @overload
    def create_chat_completion(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        stream: Literal[False] = False,
        **kwargs: object,
    ) -> "CreateChatCompletionResponse": ...

    @overload
    def create_chat_completion(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        stream: Literal[True],
        **kwargs: object,
    ) -> "Iterator[CreateChatCompletionStreamResponse]": ...

    def tokenize(self, text: bytes, *, add_bos: bool = True) -> list[int]:
        """The token ids of ``text``."""
        ...

    def reset(self) -> None:
        """Clear the context state, so the next completion starts from a cold cache."""
        ...


class _LlamaFactory(Protocol):
    """``llama_cpp.Llama``'s constructor: model path, chat handler, then numbers and flags."""

    def __call__(self, *, model_path: str, chat_handler: object, **options: int) -> ChatModel: ...


class _LlamaChatFormat(ChatFormatModule, Protocol):
    """``llama_cpp.llama_chat_format``: the template formatter and the handler serving it."""

    def chat_formatter_to_chat_completion_handler(
        self, formatter: NonThinkingFormatter, /
    ) -> object:
        """The chat handler ``Llama`` renders every conversation through."""
        ...


class _LlamaCpp(Protocol):
    """The members of the ``llama_cpp`` package this module uses."""

    Llama: _LlamaFactory
    llama_chat_format: _LlamaChatFormat
    # The low-level ctypes binding. Its functions vary by build, so ``_binding``
    # probes each one by name.
    llama_cpp: object


class _WarmUpModel(Protocol):
    """``llama_cpp.Llama``'s raw completion, which only the warm-up calls."""

    def create_completion(self, *, prompt: list[int], max_tokens: int) -> object:
        """Complete a prompt given as token ids."""
        ...


class _PerfCounters(Protocol):
    """The fields of llama.cpp's ``llama_perf_context_data`` the stats read."""

    n_p_eval: int
    n_eval: int
    t_p_eval_ms: float
    t_eval_ms: float


class SummarizationCancelledError(Exception):
    """Raised between chunks when the caller requests a clean stop.

    Attributes:
        result: What the run had done when it stopped, when the raiser knows it.
    """

    def __init__(self, result: "CancelledRun | None" = None) -> None:
        """Record the stopped run's counts, if any."""
        super().__init__()
        self.result: CancelledRun | None = result


def _binding(module: object, name: str) -> Callable[..., object] | None:
    """A function of llama-cpp's low-level binding, or ``None`` on a build without it."""
    found: object = getattr(module, name, None)
    return found if callable(found) else None


def _raise_if_cancelled(should_cancel: Callable[[], bool] | None) -> None:
    if should_cancel and should_cancel():
        raise SummarizationCancelledError


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    """A pinned catalog entry: the bytes it names are identified by `sha256` at `revision`."""

    id: str
    name: str
    repo_id: str
    filename: str
    revision: str
    sha256: str
    size_bytes: int
    license: str
    n_ctx: int
    min_ram_gb: float
    min_vram_gb: float | None
    peak_rss_mb: int
    retired: bool

    @property
    def size_gb(self) -> float:
        """The file size in decimal gigabytes."""
        return self.size_bytes / 10**9


DEFAULT_MODEL_ID = "qwen3-4b-instruct-2507-q4_k_m"

CATALOG: tuple[ModelConfig, ...] = (
    # Qwen3 4B Instruct (2507 refresh): a non-thinking instruct model that, in
    # side-by-side testing, produced markedly more structured and faithful
    # summaries than the previous Mistral 7B v0.2 default while being smaller
    # (2.5 GB vs 4.4 GB) and faster. GGUFs are sourced from Unsloth, since the
    # old TheBloke repos are no longer maintained.
    ModelConfig(
        id=DEFAULT_MODEL_ID,
        name="Qwen3 4B Instruct 2507",
        repo_id="unsloth/Qwen3-4B-Instruct-2507-GGUF",
        filename="Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        revision="a06e946bb6b655725eafa393f4a9745d460374c9",
        sha256="3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
        size_bytes=2497281120,
        license="Apache-2.0",
        n_ctx=8192,
        min_ram_gb=14.0,
        min_vram_gb=None,
        peak_rss_mb=5716,
        retired=False,
    ),
)

DEFAULT_MODEL: ModelConfig = next(entry for entry in CATALOG if entry.id == DEFAULT_MODEL_ID)


@dataclass(frozen=True)
class ModelRecord:
    """One model file as the app sees it: its catalog entry, if any, and its header facts.

    Attributes:
        key: The catalog id, or the file's absolute path for a local file.
        config: The catalog entry, or ``None`` for a local file.
        path: Where the file is (or would be).
        present: Whether the file exists.
        size_bytes: The catalog size; for a local file its size on disk (0 when absent).
        name: The display name; a local file's is whatever its author wrote, cut to one line.
        license: The catalog license, else the header's, else ``None``.
        facts: The header facts; ``None`` when absent or refused.
        render: The chat-template check's verdict; ``None`` until checked.
        refusal: Why the header was refused, as a stable code; ``None`` otherwise.
        link: Whether ``path`` is a link to a file kept elsewhere.
    """

    key: str
    config: ModelConfig | None
    path: Path
    present: bool
    size_bytes: int
    name: str
    license: str | None
    facts: GgufFacts | None
    render: Literal["ok", "merge_system"] | None
    refusal: str | None
    link: bool = False


# What a one-line name cannot hold: every space, line break and control character,
# and the bidirectional overrides and isolates, which reorder the text around them.
_NAME_BREAKS = re.compile(r"[\s\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]+")
# Longer than any published model's name; a header can hold megabytes.
_NAME_MAX = 80


def _display_name(text: str) -> str:
    """``text`` as one short line; empty when it holds nothing to show."""
    name = _NAME_BREAKS.sub(" ", text).strip()
    return name if len(name) <= _NAME_MAX else name[: _NAME_MAX - 1].rstrip() + "…"


def build_model_record(path: Path, config: ModelConfig | None) -> ModelRecord:
    """Describe a model file: a catalog entry's or a local file's.

    Args:
        path: The file; it need not exist.
        config: The catalog entry the file belongs to, or ``None`` for a local file.

    Returns:
        The record. A file whose header is refused carries ``facts None`` and the
        refusal code.
    """
    present = path.is_file()
    link = path.is_symlink()
    facts: GgufFacts | None = None
    refusal: str | None = None
    if present:
        try:
            facts = inspect_gguf(path)
        except IncompatibleModelError as exc:
            refusal = exc.reason
    if config is not None:
        return ModelRecord(
            key=config.id,
            config=config,
            path=path,
            present=present,
            size_bytes=config.size_bytes,
            name=config.name,
            license=config.license,
            facts=facts,
            render=None,
            refusal=refusal,
            link=link,
        )
    named = "" if facts is None else facts.name or ""
    return ModelRecord(
        key=str(path.absolute()),
        config=None,
        path=path,
        present=present,
        size_bytes=path.stat().st_size if present else 0,
        name=_display_name(named) or _display_name(path.stem),
        license=facts.license if facts is not None else None,
        facts=facts,
        render=None,
        refusal=refusal,
        link=link,
    )


# Summarization tuning -------------------------------------------------------
# Chunks are cut by characters at the document's own measured chars-per-token
# (~3.4 for English, ~1.3 for Chinese, on the model's real tokenizer); this
# headroom absorbs density varying within a document, so few pieces need a
# second cut.
_CHUNK_HEADROOM = 0.9
# Tokens reserved for everything in a request that isn't the document itself
# (system prompt, instruction, the language directive stated twice, chat-template
# overhead).
_SCAFFOLD_TOKENS = 560
# The document room every step keeps: a step's output budget is capped so its
# input never drops below this, and prompt plus output always fit the window.
_MIN_CHUNK_TOKENS = 512
# The fewest partials a prose reduce group holds, so every level shrinks the count.
_MIN_GROUP_PARTIALS = 2
# Each step's output budget before the window caps it, by step id. A prose step
# asks the same of every type. J1 Detailed is absent: it scales with the points
# it asks for. CG / CT ask for ids (Detailed) or whole points (Structured).
# JM Structured asks for a whole Structured summary's shape until its map
# output is measured.
_STEP_OUTPUT_TOKENS: dict[tuple[str, str], int] = {
    **{(step, kind): 1024 for step in ("B1", "BM", "BR", "F1", "FS") for kind in SUMMARY_TYPES},
    **{(step, kind): 512 for step in ("PP", "FR") for kind in SUMMARY_TYPES},
    ("JM", SUMMARY_TYPE_DETAILED): 1024,
    ("J1", SUMMARY_TYPE_STRUCTURED): 3072,
    ("JM", SUMMARY_TYPE_STRUCTURED): 3072,
    ("CG", SUMMARY_TYPE_DETAILED): 512,
    ("CT", SUMMARY_TYPE_DETAILED): 512,
    ("CG", SUMMARY_TYPE_STRUCTURED): 1024,
    ("CT", SUMMARY_TYPE_STRUCTURED): 1024,
}
# J1 Detailed's output budget per point asked, plus one for the lead.
_TOKENS_PER_POINT = 256
# A local file's context window at most: its trained window can be far larger
# than the memory a summary needs.
LOCAL_N_CTX = 8192


def resolve_n_ctx(model_n_ctx: int, ceiling: int | None) -> int:
    """The context a model loads at: its own, under the memory ceiling, never below the floor.

    ``ceiling`` only guards against running out of memory; ``None`` means no cap.
    A ceiling below the floor still loads at the floor.
    """
    capped = model_n_ctx if ceiling is None else min(model_n_ctx, ceiling)
    return max(N_CTX_FLOOR, capped)


def local_n_ctx(trained_ctx: int | None) -> int:
    """A local file's context window: its trained one, capped at ``LOCAL_N_CTX``."""
    return LOCAL_N_CTX if trained_ctx is None else min(LOCAL_N_CTX, trained_ctx)


_CLOSED_MESSAGE = "Summarizer has been closed; create a new instance."
_BUSY_MESSAGE = "A summary request is already running on this summarizer."
_NO_ANSWER_MESSAGE = "The model returned no text. Try again, or choose another model."

# The warm-up's fixed, content-free prompts, as token counts. A GPU compiles a
# kernel the first time a batch of a new size class runs, and a real prompt runs
# as 512-token batches plus a tail of any size, so these cover every shape: two
# full batches (the second attends past the first) with a 68-token tail, 40- and
# 20-token batches, and each of 2 to 8 tokens, which get a kernel per size.
# Generating two tokens covers the single-token decode. Missing one of them cost
# the first summary up to 3 s on a cold shader cache.
_WARM_UP_PROMPTS = (1092, 40, 20, 2, 3, 4, 5, 6, 7, 8)
_WARM_UP_TEXT = b" a"

_SYSTEM_PROMPT = (
    "You are a precise document-summarization assistant. Produce only the "
    "requested summary, based solely on the provided document. Do not add a "
    "preamble, a sign-off, or follow-up questions."
)

# Sentence range the Brief summary asks for.
BRIEF_SENTENCES = (3, 5)

_SUMMARY_INSTRUCTIONS = {
    SUMMARY_TYPE_BRIEF: (
        "Summarize the document below in one concise paragraph "
        f"({BRIEF_SENTENCES[0]}-{BRIEF_SENTENCES[1]} sentences), "
        "focusing on the main topic, key findings, and conclusions."
    ),
    # The prose fallbacks ask for the shape the JSON step would have given:
    # {N}, {S} and {C} are filled per request by _fill_counts.
    SUMMARY_TYPE_DETAILED: (
        "Summarize the document below. On the first line, write one sentence that "
        "gives an overview of the whole document. Then write exactly {N} key points, "
        'each on its own line starting with "- ".'
    ),
    SUMMARY_TYPE_STRUCTURED: (
        "Summarize the document below under four headings, each on its own line and "
        "written exactly as shown: PURPOSE, METHOD, RESULTS, CONCLUSIONS. Under "
        "PURPOSE, METHOD and RESULTS write up to {S} points each, and under "
        'CONCLUSIONS 1 to {C}; write each point on its own line starting with "- ".'
    ),
}


# Output language ------------------------------------------------------------
# Every prompt here is written in English, which biases a multilingual model
# toward answering in English: a Chinese document carrying a few English
# acronyms was reported coming back summarized entirely in English, while the
# same document without them summarized in Chinese. Nothing previously told the
# model what language to answer in, so it inferred one from the prompt plus the
# document. Every request now states the language explicitly.
LANGUAGE_AUTO = "auto"

# Offered by the GUI picker and named in the CLI's --language help. Any other
# non-empty name is still accepted and passed to the model verbatim, so a
# language missing from this list is a one-word CLI flag away.
OUTPUT_LANGUAGES = (
    LANGUAGE_AUTO,
    "English",
    "Chinese",
    "Traditional Chinese",
    "Spanish",
    "French",
    "German",
    "Portuguese",
    "Italian",
    "Dutch",
    "Polish",
    "Russian",
    "Ukrainian",
    "Turkish",
    "Arabic",
    "Hindi",
    "Japanese",
    "Korean",
    "Vietnamese",
)

# A language name is interpolated straight into the prompt, so it is collapsed
# to one short line first — a pasted paragraph must not become instructions.
_MAX_LANGUAGE_LEN = 40

# Used only when detection finds no language: every other request names the
# detected or chosen language outright, which the model follows far more reliably.
_AUTO_LANGUAGE_DIRECTIVE = (
    "Write the summary in the language the body of the document is written in. "
    "Do not switch to English unless the document itself is in English. "
    "Isolated foreign-language names, acronyms and technical terms do not change the language."
)


def normalize_language(language: str | None) -> str:
    """Coerce a user-supplied output language to a safe single-line value.

    Returns ``LANGUAGE_AUTO`` for anything empty or unset, so every caller can
    pass whatever it has (a CLI flag, a hand-edited settings file) without
    pre-validating.
    """
    if not language:
        return LANGUAGE_AUTO
    cleaned = " ".join(language.split())[:_MAX_LANGUAGE_LEN].strip()
    if not cleaned or cleaned.lower() == LANGUAGE_AUTO:
        return LANGUAGE_AUTO
    return cleaned


def _language_directive(language: str) -> str:
    """The sentence appended to a prompt to pin the summary's language."""
    language = normalize_language(language)
    if language == LANGUAGE_AUTO:
        return _AUTO_LANGUAGE_DIRECTIVE
    return (
        f"Write the summary in {language}, even when the document is written in another language."
    )


# A JSON step told to write in another language also translated its quotes, so
# none could be located in the source. JSON steps name the fields to write in
# the target language and keep every quote verbatim.
_QUOTE_CLAUSE = (
    'Copy each "quote" exactly as it appears in the document, in the document\'s own '
    "language; never translate a quote."
)
# The free-text fields each JSON shape carries; Structured has no "lead". A
# consolidation answers with ids, so it writes only its lead (Detailed) or its
# conclusions (Structured).
_DETAILED_JSON_FIELDS = '"lead" and every "text"'
_STRUCTURED_JSON_FIELDS = 'every "text"'
_DETAILED_CONSOLIDATION_FIELDS = '"lead"'
_STRUCTURED_CONSOLIDATION_FIELDS = 'every "conclusions" entry'


def _json_language_directive(language: str, fields: str = _DETAILED_JSON_FIELDS) -> str:
    """The language sentence for a JSON step.

    It names the free-text fields its output carries, and keeps every quote in
    the document's language. A named language comes after the quote clause and
    the sentence ends on its name: a small model follows the last language it
    reads, and the clause ends on the document's own.
    """
    language = normalize_language(language)
    if language == LANGUAGE_AUTO:
        return f"{_AUTO_LANGUAGE_DIRECTIVE} {_QUOTE_CLAUSE}"
    return f"{_QUOTE_CLAUSE} Write {fields} in {language}."


# Where a request's output language came from: named by the caller, detected
# in the document, or neither (the model is told to match the document).
LanguageSource = Literal["chosen", "detected", "undetected"]


def _resolve_output_language(requested: str | None, text: str) -> tuple[str, LanguageSource]:
    """Resolve a request's output language once, before its first model call.

    Every step of the request uses the returned value; nothing inside a request
    detects again.
    """
    language = normalize_language(requested)
    source: LanguageSource
    if language != LANGUAGE_AUTO:
        source = "chosen"
    else:
        detected = _language_detection.detect_language(text)
        if detected is None:
            source = "undetected"
        else:
            language, source = detected, "detected"
    log_info(f"language={language} ({source})")
    return language, source


def _split_into_chunks(text: str, max_chars: int) -> list[str]:
    """Split `text` into chunks no larger than `max_chars`.

    Prefers paragraph boundaries (blank-line separated), keeping chunks
    coherent. A single paragraph longer than `max_chars` is hard-split as a
    last resort. Pure function (no model state) so it can be unit-tested
    directly.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current = ""
    for para in text.split("\n\n"):
        if len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(para[i : i + max_chars] for i in range(0, len(para), max_chars))
            continue
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = para
    if current:
        chunks.append(current)
    return chunks


def _paragraph_chunks(text: str, max_chars: int) -> list[tuple[str, int]]:
    """``_split_into_chunks`` in ``Summarizer.chunks_within``'s pair shape.

    The prose path never reads the offsets, so they are all 0.
    """
    return [(chunk, 0) for chunk in _split_into_chunks(text, max_chars)]


# Structured, source-grounded summaries -------------------------------------- #
# These power the GUI's provenance feature: discrete points, each grounded in a
# source sentence. Both entry points run one private request through these
# steps; ``summarize`` is only the request's rendered text, and no step calls
# an entry point again.

# Reasoning/grounding is more reliable with a strict JSON contract, so the JSON
# steps use their own system prompt. Each path has one sampling constant below,
# and every completion of a request carries the request's seed: seed 0 resets
# the model's cache once before the first completion; a seed n >= 1 does not,
# and samples at the Regenerate temperature.
_STRUCTURED_SYSTEM_PROMPT = (
    "You are a precise document-summarization assistant. Output ONLY valid JSON "
    "matching the requested shape, with no preamble or commentary. Ground every "
    'point in the document: each "quote" must be a sentence copied verbatim from '
    "the document that supports the point."
)
# Sampling per path. Every completion passes all five values: llama-cpp-python's
# own defaults (temperature 0.2, top_p 0.95) differ from these, and its other
# three match only by coincidence.
_PROSE_SAMPLING: dict[str, float] = {
    "temperature": 0.3,
    "top_p": 0.9,
    "top_k": 40,
    "min_p": 0.05,
    "repeat_penalty": 1.0,
}
_JSON_SAMPLING: dict[str, float] = {
    "temperature": 0.1,
    "top_p": 0.9,
    "top_k": 40,
    "min_p": 0.05,
    "repeat_penalty": 1.0,
}
# Regenerate (seed >= 1) replaces either path's temperature and keeps the other
# four values. At the path's own temperature a new seed often picks the same
# words again, so the "new" summary opened like the last one or nearly copied it.
_REGENERATE_TEMPERATURE = 1.0
# The steps that answer in JSON: single pass, map, and consolidation.
_JSON_STEPS = frozenset({"J1", "JM", "CG", "CT"})
# The progress stage each step's call reports when it starts: reading the
# document, combining what was read, or the prose fallback.
_STEP_STAGES: dict[str, str] = {
    "B1": "reading",
    "BM": "reading",
    "J1": "reading",
    "JM": "reading",
    "PP": "reading",
    "BR": "combining",
    "CG": "combining",
    "CT": "combining",
    "F1": "fallback",
    "FR": "fallback",
    "FS": "fallback",
}
# JSON output is denser than prose, so reserve more of the context window for
# the response than the prose path's _SCAFFOLD_TOKENS does. It also pays for
# the JSON language directive, quote clause included, stated twice.
_STRUCTURED_SCAFFOLD_TOKENS = 910
# Point counts. A Detailed single pass asks for more points the longer the
# document; each map part asks for MAP_POINT_COUNT, and a Structured map part
# for MAP_CONCLUSIONS conclusions, so a part's answer stays small.
MAP_POINT_COUNT = 3
SECTION_POINT_MAX = 3
CONCLUSIONS_MAX = 3
MAP_CONCLUSIONS = 1
# The stretches of a document a summary's cited points must all reach: its
# beginning, middle and end. Three, the fewest points a summary asks for.
_THIRDS = 3
# (documents below this many tokens, points they ask for); longer ones ask for
# _LONGEST_POINT_COUNT. The one table of these thresholds.
_POINT_COUNT_STEPS = ((8_000, 3), (32_001, 5))
_LONGEST_POINT_COUNT = 7
# Structured-summary sections, in render order. CONCLUSIONS is a synthesis with
# no single supporting sentence, so it carries no quote.
_STRUCTURED_SECTIONS = ("PURPOSE", "METHOD", "RESULTS", "CONCLUSIONS")

# {N}, {S} and {C} are filled per request by _fill_counts.
_DETAILED_JSON_INSTRUCTION = (
    "Summarize the document as a JSON object of the form "
    '{"lead": "<one-sentence overview>", "points": [{"text": "<key point>", '
    '"quote": "<verbatim supporting sentence from the document>"}]}. '
    "Provide exactly {N} points, each with a verbatim quote."
)
# A Detailed map part's text. A model asked only for points quotes each part's
# start, so a two-part document's last third went uncited: this one's form holds
# one point per stretch of the part, MAP_POINT_COUNT in all.
_DETAILED_MAP_INSTRUCTION = (
    "Read the document to its end, then summarize it as a JSON object of the form "
    '{"lead": "<one-sentence overview>", "points": ['
    '{"text": "<key point from the beginning of the document>", '
    '"quote": "<verbatim supporting sentence from the beginning>"}, '
    '{"text": "<key point from the middle of the document>", '
    '"quote": "<verbatim supporting sentence from the middle>"}, '
    '{"text": "<key point from the end of the document>", '
    '"quote": "<verbatim supporting sentence from the end>"}]}. '
    "Provide exactly {N} points in document order, each with a verbatim quote."
)
_STRUCTURED_JSON_INSTRUCTION = (
    "Summarize the document as a JSON object of the form "
    '{"sections": {"PURPOSE": [{"text": "...", "quote": "<verbatim sentence>"}], '
    '"METHOD": [...], "RESULTS": [...], "CONCLUSIONS": [{"text": "..."}]}}. '
    "Every PURPOSE, METHOD, and RESULTS point must include a verbatim quote from "
    "the document; CONCLUSIONS is a synthesis and needs no quote. "
    "Give up to {S} points in each of PURPOSE, METHOD and RESULTS, "
    "and up to {C} in CONCLUSIONS."
)
# Consolidation chooses by id from the pool of every part's points, so the
# summary draws on the whole document; it never rewrites a point. Detailed's
# {N} is the request's N, at most the numbered lines.
_DETAILED_CONSOLIDATION_INSTRUCTION = (
    "Below are key points taken from consecutive sections of a single document, "
    "in document order. Return a JSON object of the form "
    '{"lead": "<one-sentence overview of the whole document>", "select": [<id>, ...]}. '
    "Select exactly {N} ids of numbered points, choosing points that together cover "
    "the whole document from beginning to end without repeating each other. "
    'Lines marked "context" have no id and cannot be selected.'
)
_STRUCTURED_CONSOLIDATION_INSTRUCTION = (
    "Below are key points taken from consecutive sections of a single document, "
    "in document order; each numbered point is marked with its section. Return a "
    'JSON object of the form {"sections": {"PURPOSE": [<id>, ...], "METHOD": [<id>, ...], '
    '"RESULTS": [<id>, ...]}, "conclusions": ["<takeaway>", ...]}. For PURPOSE, METHOD '
    "and RESULTS, select up to {S} ids each from the points marked with that section, "
    "choosing points that together cover the whole document. Then write 1 to {C} "
    "conclusions: the main takeaways of the whole document. "
    'Lines marked "context" have no id and cannot be selected.'
)
# The steps that answer with pool ids.
_CONSOLIDATION_STEPS = frozenset({"CG", "CT"})


def detailed_point_count(document_tokens: int) -> int:
    """The points a Detailed summary asks for: 3 below 8,000 tokens, 5 up to 32,000, then 7."""
    return next(
        (count for bound, count in _POINT_COUNT_STEPS if document_tokens < bound),
        _LONGEST_POINT_COUNT,
    )


def _fill_counts(template: str, points: int, conclusions: int = CONCLUSIONS_MAX) -> str:
    """``template`` with its point count, per-section cap and conclusions bound written in."""
    return (
        template.replace("{N}", str(points))
        .replace("{S}", str(SECTION_POINT_MAX))
        .replace("{C}", str(conclusions))
    )


class _FieldCaps(NamedTuple):
    """The most characters each string of a JSON answer may hold, Structured's then Detailed's."""

    text: int  # a PURPOSE, METHOD or RESULTS point's text
    quote: int
    conclusion: int  # a CONCLUSIONS point's text
    lead: int  # a Detailed answer's overview, a consolidation's included
    detailed_text: int
    detailed_quote: int


# By script. Each cap is at least the 99th percentile its field reached in
# answers of its type that finished, on a corpus of CJK and other-script
# documents. A model looping inside one string otherwise writes it until the
# step's output budget runs out, and the cut answer no longer parses. The caps
# bound one string each: an answer with every string at its cap can still
# outgrow that budget. What a string that ended at its cap is worth is
# ``_settled``'s to say, and for a quote ``_locate``'s. Two caps sit
# lower: llama-cpp-python writes
# maxLength n as n nested optional groups, and llama.cpp's grammar parser takes
# at most GRAMMAR_MAX_STRING of them. Above it the parser refuses the grammar and
# the call segfaults on Linux and dies on an access violation on Windows
# (measured on llama-cpp-python 0.3.35 at 1,500, 2,000 and 3,000). So an
# other-script conclusion, whose 99th percentile is about 4,700, stops at it, and
# so does an other-script Detailed quote: 1% of them were longer, a map part's
# 99th percentile being about 1,130.
GRAMMAR_MAX_STRING = 1000
_FIELD_CAPS = {
    "cjk": _FieldCaps(
        text=200, quote=200, conclusion=500, lead=350, detailed_text=250, detailed_quote=300
    ),
    "other": _FieldCaps(
        text=650,
        quote=700,
        conclusion=GRAMMAR_MAX_STRING,
        lead=450,
        detailed_text=400,
        detailed_quote=GRAMMAR_MAX_STRING,
    ),
}
# Han, kana and Hangul (escaped, so Unicode normalization of this file cannot
# fold a range endpoint).
_CJK_LETTER = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
# Words and codes naming an output language written in those scripts, casefolded:
# ``-l`` takes any name, so "Simplified Chinese" and "zh-TW" count as Chinese does.
_CJK_LANGUAGE_WORDS = frozenset(
    {"chinese", "mandarin", "cantonese", "japanese", "korean"}
    | {"zh", "zho", "cmn", "yue", "ja", "jpn", "ko", "kor"}
)


def _script(text: str) -> str:
    """``"cjk"`` when half or more of ``text``'s letters match ``_CJK_LETTER``, else ``"other"``."""
    letters = sum(c.isalpha() for c in text)
    return "cjk" if 2 * len(_CJK_LETTER.findall(text)) >= max(letters, 1) else "other"


def _named_script(language: str) -> str:
    """The script the output language ``language`` is written in, by its name."""
    words = re.split(r"[\W_]+", language.casefold())
    return "other" if _CJK_LANGUAGE_WORDS.isdisjoint(words) else "cjk"


def _field_caps(language: str, text: str) -> _FieldCaps:
    """A JSON step's caps over ``text``, told to write in ``language``.

    A quote is copied from ``text``, so its cap follows that text's script.
    Everything else follows the named language's script, or the document's when
    no language is named.
    """
    document = _script(text)
    if language == LANGUAGE_AUTO:
        output = document
    elif _script(language) == "cjk":
        output = "cjk"
    else:
        output = _named_script(language)
    copied = _FIELD_CAPS[document]
    return _FIELD_CAPS[output]._replace(quote=copied.quote, detailed_quote=copied.detailed_quote)


def _string(max_chars: int) -> dict[str, object]:
    """A JSON schema string, at most ``max_chars`` characters."""
    return {"type": "string", "maxLength": max_chars}


def _point_items(text_max: int, quote_max: int | None = None) -> dict[str, object]:
    """One point object of a JSON schema: its text, and its quote when that has a cap."""
    properties = {"text": _string(text_max)}
    if quote_max is not None:
        properties["quote"] = _string(quote_max)
    return {"type": "object", "properties": properties, "required": list(properties)}


def _json_schema(
    summary_type: str, points: int, conclusions: int, caps: _FieldCaps
) -> dict[str, object]:
    """A JSON step's ``response_format`` schema: every key required, arrays bounded.

    Detailed: at most ``points`` points. Structured: at most ``SECTION_POINT_MAX``
    per quoted section and ``conclusions`` conclusions. Every string is within
    ``caps``.
    """
    if summary_type == SUMMARY_TYPE_DETAILED:
        properties: dict[str, object] = {
            "lead": _string(caps.lead),
            "points": {
                "type": "array",
                "maxItems": points,
                "items": _point_items(caps.detailed_text, caps.detailed_quote),
            },
        }
        return {"type": "object", "properties": properties, "required": ["lead", "points"]}
    point = _point_items(caps.text, caps.quote)
    sections: dict[str, object] = {
        name: {"type": "array", "maxItems": SECTION_POINT_MAX, "items": point}
        for name in _STRUCTURED_SECTIONS[:-1]
    }
    sections["CONCLUSIONS"] = {
        "type": "array",
        "maxItems": conclusions,
        "items": _point_items(caps.conclusion),
    }
    section_object = {
        "type": "object",
        "properties": sections,
        "required": list(_STRUCTURED_SECTIONS),
    }
    return {"type": "object", "properties": {"sections": section_object}, "required": ["sections"]}


def _id_items(bound: int) -> dict[str, object]:
    """A consolidation schema's array of at most ``bound`` pool ids."""
    return {"type": "array", "maxItems": bound, "items": {"type": "integer"}}


def _consolidation_schema(summary_type: str, points: int, caps: _FieldCaps) -> dict[str, object]:
    """A consolidation's ``response_format`` schema: every key required, arrays bounded.

    Detailed: a lead and at most ``points`` ids. Structured: at most
    ``SECTION_POINT_MAX`` ids per quoted section and 1 to ``CONCLUSIONS_MAX``
    conclusions. Every string is within ``caps``.
    """
    if summary_type == SUMMARY_TYPE_DETAILED:
        properties: dict[str, object] = {"lead": _string(caps.lead), "select": _id_items(points)}
        return {"type": "object", "properties": properties, "required": ["lead", "select"]}
    sections = {name: _id_items(SECTION_POINT_MAX) for name in _STRUCTURED_SECTIONS[:-1]}
    conclusions = {
        "type": "array",
        "minItems": 1,
        "maxItems": CONCLUSIONS_MAX,
        "items": _string(caps.conclusion),
    }
    properties = {
        "sections": {"type": "object", "properties": sections, "required": list(sections)},
        "conclusions": conclusions,
    }
    return {"type": "object", "properties": properties, "required": ["sections", "conclusions"]}


# A string is compared with itself in windows of this many characters. In a loop
# most windows occur again; of a real model's strings at their caps, the normal
# ones repeated at most 12% of theirs and the looping ones 52% or more. A list of
# clauses with a common beginning reaches 67%, so a loop must also repeat one
# stretch of a quarter of the string: in the looping ones the longest was 28% of
# it or more, in such lists 20%.
_LOOP_WINDOW = 20
_LOOP_STRETCH = 4
# A full stop after a digit may be a decimal's point, a list's number or a date.
_NUMBER_STOP = re.compile(r"\d\.$")
# The word before a sentence's full stop, and the closing marks after it.
_LAST_WORD = re.compile(r"([^\W\d_]+)\.\W*$")
# Words whose full stop ends no sentence, beside the English ones that
# ``split_sentences`` knows. Kept here: where a cut text may end is a stricter
# question than where a source's sentences lie, which citations are built on.
_ABBREVIATION = re.compile(
    # German
    "abb|abs|anm|art|aufl|bd|bspw|buchst|bzw|ca|d|evtl|gem|ggf|hrsg|i|inkl|insb|kap|mio|mrd|n|nr|"
    "o|rn|rz|s|str|tel|u|v|vgl|z|zzgl|ziff|"
    # French, Spanish, Italian
    "ap|apr|aprox|artt|av|avda|avv|capp|chap|dott|dra|ee|ej|env|lett|mlle|mme|núm|núms|p|pag|"
    "pagg|pág|págs|réf|sect|sig|sra|éd|"
    # Russian
    "акад|гл|им|млн|млрд|напр|п|проф|рис|см|ст|стр|т|табл|тыс|ул"
)
# An unlisted word this short may be an abbreviation too, if the text runs on.
_SHORT_WORD = 3


class _LoopedError(Exception):
    """A string ran to its cap repeating itself."""


def _repeated(text: str, width: int) -> float:
    """The share of ``text``'s windows of ``width`` characters that occur more than once."""
    starts = range(len(text) - width + 1)
    windows = Counter(text[i : i + width] for i in starts)
    return sum(count for count in windows.values() if count > 1) / len(starts)


def _loops(text: str) -> bool:
    """Whether ``text``, a string at its cap, mostly repeats itself, a long stretch included."""
    stretch = len(text) // _LOOP_STRETCH
    return 2 * _repeated(text, _LOOP_WINDOW) > 1 and _repeated(text, stretch) > 0


def _whole_sentences(text: str) -> list[tuple[int, int]]:
    """The spans of ``text``'s sentences, without one that its end cuts through."""
    # A word put after the text joins an unended last sentence, and only that one.
    return split_sentences(f"{text} x")[:-1]


def _is_sure_end(sentence: str, rest: str) -> bool | None:
    """Whether ``sentence`` ends before ``rest``, not at an abbreviation; ``None``: it may."""
    if _NUMBER_STOP.search(sentence):
        return False
    last = _LAST_WORD.search(sentence)
    word = last[1].lower() if last else ""
    # Only a script with capitals shows by a small letter that a sentence runs on.
    if not word.islower():
        return True
    if _ABBREVIATION.fullmatch(word):
        return False
    after = rest.lstrip()[:1]
    if len(word) > _SHORT_WORD or not (after.isdigit() or after.islower()):
        return True
    return False if len(word) == 1 else None


def _trimmed(text: str) -> str:
    """``text`` up to its last whole sentence, or all of it when less than half would stay.

    An end that may be an abbreviation's is passed over once: items that begin
    with a number or a small letter would otherwise be passed over all the way up.
    """
    passed = False
    for start, end in reversed(_whole_sentences(text)):
        if 2 * end < len(text):
            break
        sure = _is_sure_end(text[start:end], text[end:])
        if sure or (sure is None and passed):
            return text[:end]
        passed = passed or sure is None
    return text


def _settled(value: object, schema: Mapping[str, object]) -> object:
    """``value``, an answer to ``schema``, with no string left broken off at its cap.

    A lead, text or conclusion that ended there loses its unfinished sentence.
    A quote is copied, not written: ``_locate`` deals with one that was cut.

    Raises:
        _LoopedError: One of them ended there because it repeats itself.
    """
    if isinstance(value, dict):
        fields = cast("dict[str, dict[str, object]]", schema.get("properties", {}))
        return {
            key: item if key == "quote" else _settled(item, fields.get(key, {}))
            for key, item in cast("dict[str, object]", value).items()
        }
    if isinstance(value, list):
        items = cast("dict[str, object]", schema.get("items", {}))
        return [_settled(item, items) for item in cast("list[object]", value)]
    if not isinstance(value, str) or len(value) != schema.get("maxLength"):
        return value
    if _loops(value):
        raise _LoopedError
    return _trimmed(value)


def _json_instruction(summary_type: str) -> str:
    """The single-pass text of ``summary_type``, its counts not yet filled."""
    if summary_type == SUMMARY_TYPE_DETAILED:
        return _DETAILED_JSON_INSTRUCTION
    return _STRUCTURED_JSON_INSTRUCTION


def _map_instruction(summary_type: str) -> str:
    """The map step's text of ``summary_type``: Structured shares its single pass's."""
    if summary_type == SUMMARY_TYPE_DETAILED:
        return _DETAILED_MAP_INSTRUCTION
    return _STRUCTURED_JSON_INSTRUCTION


def _json_fields(step: str, summary_type: str) -> str:
    """The free-text fields step ``step``'s answer carries, named in its language directive."""
    detailed = summary_type == SUMMARY_TYPE_DETAILED
    if step in _CONSOLIDATION_STEPS:
        return _DETAILED_CONSOLIDATION_FIELDS if detailed else _STRUCTURED_CONSOLIDATION_FIELDS
    return _DETAILED_JSON_FIELDS if detailed else _STRUCTURED_JSON_FIELDS


@dataclass(frozen=True)
class SummaryProgress:
    """Where a summary request is, sent before each model call.

    ``stage`` is ``"reading"`` when a call over the document starts,
    ``"writing"`` at such a call's first streamed token, ``"combining"`` for a
    reduce or consolidation call and ``"fallback"`` for a prose fallback call.
    ``step`` counts the calls finished and ``steps`` the calls planned, which
    grows as the run schedules more calls.
    """

    stage: str
    step: int
    steps: int


@dataclass(frozen=True)
class SummaryPoint:
    """One summary claim, optionally grounded in a source sentence."""

    text: str
    citation: SourceSpan | None = None


@dataclass(frozen=True)
class RunStats:
    """One summary request's cost, summed over every completion it issued.

    The three counter fields are ``None`` when the backend exposes no counters.
    """

    calls: int  # completions the request issued, every step
    truncated_calls: int  # completions ending finish_reason == "length"
    prompt_tokens: int | None  # prompt length summed over calls
    prompt_evaluated: int | None  # n_p_eval deltas; < prompt_tokens on a prefix hit
    prompt_seconds: float | None  # t_p_eval_ms deltas / 1000
    generated_tokens: int  # n_eval deltas; without counters, _count_tokens(content)
    generation_seconds: float | None  # t_eval_ms deltas / 1000
    wall_seconds: float  # request start -> return


@dataclass(frozen=True)
class CancelledRun:
    """What a stopped run had done: its language, parts so far and cost.

    Never a ``StructuredSummary``: a stopped run's every-part-failed counts would
    break that type's invariants.
    """

    language: str
    parts_total: int
    parts_failed: int
    run_stats: RunStats


@dataclass(frozen=True)
class _PerfSnapshot:
    """llama.cpp's cumulative perf counters at one instant."""

    n_p_eval: int
    n_eval: int
    t_p_eval_ms: float
    t_eval_ms: float


def _perf_delta(before: _PerfSnapshot, after: _PerfSnapshot) -> _PerfSnapshot:
    """What one completion added to the counters."""
    return _PerfSnapshot(
        after.n_p_eval - before.n_p_eval,
        after.n_eval - before.n_eval,
        after.t_p_eval_ms - before.t_p_eval_ms,
        after.t_eval_ms - before.t_eval_ms,
    )


@final
class _RunStatsAccumulator:
    """Sums one request's completions; ``finish`` freezes the result once."""

    def __init__(self) -> None:
        self._start = time.perf_counter()
        self._calls = 0
        self._truncated = 0
        self._prompt_tokens: int | None = 0
        self._counters = True
        self._prompt_evaluated = 0
        self._prompt_ms = 0.0
        self._generated = 0
        self._generation_ms = 0.0
        self._final: RunStats | None = None

    def add_call(
        self,
        *,
        finish_reason: object,
        perf: _PerfSnapshot | None,
        usage_prompt_tokens: int | None,
        n_tokens_after: int | None,
        count_generated: Callable[[], int],
    ) -> None:
        """Add one completion, aborted or not."""
        self._calls += 1
        if finish_reason == "length":
            self._truncated += 1
        if perf is not None:
            self._prompt_evaluated += perf.n_p_eval
            self._prompt_ms += perf.t_p_eval_ms
            self._generated += perf.n_eval
            self._generation_ms += perf.t_eval_ms
        else:
            self._counters = False
            self._generated += count_generated()
        prompt: int | None = None
        if usage_prompt_tokens is not None:
            prompt = usage_prompt_tokens
        elif n_tokens_after is not None and perf is not None:
            prompt = n_tokens_after - perf.n_eval
        if prompt is None or self._prompt_tokens is None:
            self._prompt_tokens = None
        else:
            self._prompt_tokens += prompt

    def finish(self) -> RunStats:
        """The request's ``RunStats``, built on the first call and reused after."""
        if self._final is None:
            counters = self._counters
            self._final = RunStats(
                calls=self._calls,
                truncated_calls=self._truncated,
                prompt_tokens=self._prompt_tokens,
                prompt_evaluated=self._prompt_evaluated if counters else None,
                prompt_seconds=self._prompt_ms / 1000 if counters else None,
                generated_tokens=self._generated,
                generation_seconds=self._generation_ms / 1000 if counters else None,
                wall_seconds=time.perf_counter() - self._start,
            )
        return self._final


# Why a points summary fell back to prose: its one part's JSON did not parse
# (or held a string that looped until its cap, which used to break it), parsed
# to nothing, or raised; or every part of a multi-part document failed.
DegradedReason = Literal["parse", "empty", "error", "all_parts"]


@dataclass(frozen=True)
class StructuredSummary:
    """A structured summary the GUI can render with per-point provenance.

    - Brief: ``lead`` holds the single paragraph; ``points`` is empty.
    - Detailed: ``lead`` overview plus grounded ``points``.
    - Structured: ``sections`` keyed by ``_STRUCTURED_SECTIONS``.

    ``text`` is the plain-text rendering, kept so the CLI and the Save path can
    write a structured summary the same way they write a prose one.
    ``parts_total`` is how many parts the document was cut into (at least 1);
    ``parts_failed`` how many of them gave no usable points, or for Brief no text.
    ``cut_short`` says the prose result hit its token limit. ``degraded_reason``
    is set exactly when a points summary fell back to prose: every part failed.
    ``run_stats`` is what the request cost, set by ``Summarizer.summarize_structured``.
    ``language`` is the language every step was told to write in: a name, or
    ``"auto"`` when none was detected.

    Raises:
        ValueError: On build, when the counts, the reason and the content disagree.
    """

    summary_type: str
    lead: str | None
    points: list[SummaryPoint]
    sections: dict[str, list[SummaryPoint]] | None
    text: str
    parts_total: int
    parts_failed: int
    cut_short: bool
    degraded_reason: DegradedReason | None
    run_stats: RunStats | None = None
    language: str | None = None

    def __post_init__(self) -> None:
        """Refuse a result whose counts, degrade reason and content disagree."""
        problem = self._invariant_problem()
        if problem is not None:
            msg = f"StructuredSummary: {problem}"
            raise ValueError(msg)

    def _invariant_problem(self) -> str | None:
        reason = self.degraded_reason
        if reason is not None and reason not in get_args(DegradedReason):
            return f"unknown degraded_reason {reason!r}"
        if not 0 <= self.parts_failed <= self.parts_total or self.parts_total < 1:
            return f"parts_failed {self.parts_failed} of parts_total {self.parts_total}"
        all_failed = self.summary_type != SUMMARY_TYPE_BRIEF and (
            self.parts_failed == self.parts_total
        )
        if self.degraded != all_failed:
            return (
                f"degraded_reason {reason!r} with {self.parts_failed} of {self.parts_total} failed"
            )
        if self.degraded and (self.points or self.sections is not None):
            return "a degraded result carries points or sections"
        return None

    @property
    def degraded(self) -> bool:
        """Whether a points summary fell back to prose."""
        return self.degraded_reason is not None


def _split_into_chunks_with_offsets(text: str, max_chars: int) -> list[tuple[str, int]]:
    """Like ``_split_into_chunks``, but each chunk carries its base offset.

    Returns ``(chunk_text, base_offset)`` pairs where
    ``text[base_offset : base_offset + len(chunk_text)] == chunk_text`` exactly,
    so a quote located at a position within a chunk maps back to the full
    document. Splits on sentence boundaries; a single sentence longer than
    ``max_chars`` is hard-sliced.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return [(text, 0)]

    sentences = split_sentences(text)
    if not sentences:
        return [(text[i : i + max_chars], i) for i in range(0, len(text), max_chars)]

    chunks: list[tuple[str, int]] = []
    chunk_start: int | None = None
    chunk_end = 0
    for sent_start, sent_end in sentences:
        if sent_end - sent_start > max_chars:
            if chunk_start is not None:
                chunks.append((text[chunk_start:chunk_end], chunk_start))
                chunk_start = None
            for i in range(sent_start, sent_end, max_chars):
                end = min(i + max_chars, sent_end)
                chunks.append((text[i:end], i))
            continue
        if chunk_start is None:
            chunk_start, chunk_end = sent_start, sent_end
        elif sent_end - chunk_start <= max_chars:
            chunk_end = sent_end
        else:
            chunks.append((text[chunk_start:chunk_end], chunk_start))
            chunk_start, chunk_end = sent_start, sent_end
    if chunk_start is not None:
        chunks.append((text[chunk_start:chunk_end], chunk_start))
    return chunks


def _halves(text: str) -> list[tuple[str, int]]:
    """``text`` as two ``(part, offset)`` parts that meet at the sentence end nearest its middle.

    A text with no sentence boundary is cut at its middle character.
    """
    middle = len(text) / 2
    joints = [(end, start) for (_, end), (start, _) in pairwise(split_sentences(text))]
    if not joints:
        cut = -(-len(text) // 2)
        return [(text[:cut], 0), (text[cut:], cut)]
    end, start = min(joints, key=lambda joint: abs(joint[0] - middle))
    return [(text[:end], 0), (text[start:], start)]


def _scaffold_tokens(step: str) -> int:
    """The tokens step ``step``'s prompt spends on everything but the document."""
    return _STRUCTURED_SCAFFOLD_TOKENS if step in _JSON_STEPS else _SCAFFOLD_TOKENS


def parse_structured_json(raw: str) -> dict[str, object] | None:
    """Parse a JSON object from a model response, tolerantly.

    Tries a direct parse, then decodes the first ``{...}`` object even when the
    model wraps it in prose (a common small-model failure mode), ignoring any
    trailing text. Returns ``None`` if nothing parses to a JSON object — the
    caller then degrades to a prose summary.
    """
    raw = raw.strip()
    if not raw:
        return None
    data: object
    try:
        data = cast("object", json.loads(raw))
    except (json.JSONDecodeError, ValueError):
        start = raw.find("{")
        if start == -1:
            return None
        try:
            data, _ = cast("tuple[object, int]", json.JSONDecoder().raw_decode(raw, start))
        except (json.JSONDecodeError, ValueError):
            return None
    return cast("dict[str, object]", data) if isinstance(data, dict) else None


def read_raw_points(value: object) -> list[tuple[str, str]]:
    """Coerce a parsed ``points`` array into ``(text, quote)`` pairs.

    Defensive against a small local model's malformed entries: non-string or
    empty ``text`` is dropped, and a non-string/``null`` ``quote`` is treated as
    absent (so ``null`` is never searched as the literal string ``"None"``).
    """
    if not isinstance(value, list):
        return []
    points: list[tuple[str, str]] = []
    for item in cast("list[object]", value):
        if not isinstance(item, dict):
            continue
        fields = cast("dict[str, object]", item)
        text = fields.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        quote = fields.get("quote")
        quote = quote.strip() if isinstance(quote, str) else ""
        points.append((text.strip(), quote))
    return points


class _Asked(NamedTuple):
    """What a step's answer is read against: its bounds, and the request's Stop check."""

    points: int = MAP_POINT_COUNT  # the Detailed points kept
    quote_cap: int | None = None
    should_cancel: Callable[[], bool] | None = None


# An answer read with no request behind it: no cap known, nobody to stop it.
_ASKED_ALONE = _Asked()


def _asked(req: "_Request", summary_type: str, points: int, caps: _FieldCaps) -> _Asked:
    quote_cap = caps.detailed_quote if summary_type == SUMMARY_TYPE_DETAILED else caps.quote
    return _Asked(points, quote_cap, req.should_cancel)


def _locate(
    quote: str, text: str, sentences: list[tuple[int, int]], asked: _Asked
) -> SourceSpan | None:
    """The source sentence of ``quote`` in ``text``, if it verifiably has one.

    A quote over several sentences, cut at its cap, can lose the one that held
    most of it: it is searched again by its longest whole sentence.

    Raises:
        SummarizationCancelledError: The user stopped the run. Text without
            sentence ends takes long to search, so every search asks first.
    """
    _raise_if_cancelled(asked.should_cancel)
    found = locate_quote(quote, text, sentences)
    # One less: an answer's quote is stripped, and its cap may fall after a space.
    if found is not None or asked.quote_cap is None or len(quote) < asked.quote_cap - 1:
        return found
    whole = max(_whole_sentences(quote), key=lambda span: span[1] - span[0], default=None)
    if whole is None:
        return None
    _raise_if_cancelled(asked.should_cancel)
    return locate_quote(quote[whole[0] : whole[1]], text, sentences)


def _ground_points(
    raw_points: list[tuple[str, str]],
    text: str,
    base: int,
    sentences: list[tuple[int, int]],
    asked: _Asked,
) -> list[SummaryPoint]:
    """Attach a source citation to each point by locating its quote in ``text``.

    Citations are shifted by ``base`` so their offsets index the full document
    even when ``text`` is a chunk. An unlocatable quote yields no citation.
    """
    points: list[SummaryPoint] = []
    for point_text, quote in raw_points:
        citation = _locate(quote, text, sentences, asked) if quote else None
        if citation is not None and base:
            citation = SourceSpan(
                citation.start + base, citation.end + base, citation.quote, citation.score
            )
        points.append(SummaryPoint(text=point_text, citation=citation))
    return points


def _build_structured(
    parsed: dict[str, object],
    summary_type: str,
    text: str,
    base: int,
    asked: _Asked = _ASKED_ALONE,
) -> StructuredSummary:
    """Build a ``StructuredSummary`` from one parsed JSON response over ``text``.

    Whatever the model returned, at most ``asked.points`` Detailed points,
    ``SECTION_POINT_MAX`` per section and ``CONCLUSIONS_MAX`` conclusions are
    kept, in returned order.
    """
    sentences = split_sentences(text)
    if summary_type == SUMMARY_TYPE_DETAILED:
        lead = str(parsed.get("lead", "")).strip() or None
        raw = read_raw_points(parsed.get("points"))
        grounded = _ground_points(raw, text, base, sentences, asked)[: asked.points]
        return _make_structured(SUMMARY_TYPE_DETAILED, lead, grounded, None)
    found = parsed.get("sections")
    raw_sections = cast("dict[str, object]", found) if isinstance(found, dict) else {}
    sections = {
        name: _ground_points(read_raw_points(raw_sections.get(name)), text, base, sentences, asked)[
            : CONCLUSIONS_MAX if name == "CONCLUSIONS" else SECTION_POINT_MAX
        ]
        for name in _STRUCTURED_SECTIONS
    }
    return _make_structured(SUMMARY_TYPE_STRUCTURED, None, [], sections)


def _log_run_stats(stats: RunStats) -> None:
    """Log one request's counts and times on a single line, never its content."""

    def count(value: int | None) -> str:
        return "n/a" if value is None else str(value)

    def seconds(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    def rate(tokens: int | None, elapsed: float | None) -> str:
        return "n/a" if tokens is None or not elapsed else f"{tokens / elapsed:.1f}"

    log_info(
        f"run_stats calls={stats.calls} truncated={stats.truncated_calls} "
        f"prompt_tokens={count(stats.prompt_tokens)} "
        f"prompt_evaluated={count(stats.prompt_evaluated)} "
        f"prompt_s={seconds(stats.prompt_seconds)} "
        f"prompt_tok_s={rate(stats.prompt_evaluated, stats.prompt_seconds)} "
        f"generated={stats.generated_tokens} "
        f"generation_s={seconds(stats.generation_seconds)} "
        f"gen_tok_s={rate(stats.generated_tokens, stats.generation_seconds)} "
        f"wall_s={stats.wall_seconds:.3f}"
    )
    log_debug(f"Memory usage: {get_memory_usage_mb()} MB")


def _render_structured(
    summary_type: str,
    lead: str | None,
    points: list[SummaryPoint],
    sections: dict[str, list[SummaryPoint]] | None,
) -> str:
    """Render a structured summary as plain text (for the CLI / Save path)."""
    lines: list[str] = []
    if lead:
        lines.append(lead)
    if summary_type == SUMMARY_TYPE_STRUCTURED and sections:
        for name in _STRUCTURED_SECTIONS:
            section_points = sections.get(name) or []
            if not section_points:
                continue
            if lines:
                lines.append("")
            lines.append(f"{name.title()}:")
            lines.extend(f"- {point.text}" for point in section_points)
    else:
        if points and lines:
            lines.append("")
        lines.extend(f"- {point.text}" for point in points)
    return "\n".join(lines).strip()


def _make_structured(
    summary_type: str,
    lead: str | None,
    points: list[SummaryPoint],
    sections: dict[str, list[SummaryPoint]] | None,
) -> StructuredSummary:
    """Assemble a ``StructuredSummary``, rendering its ``text`` form once.

    Keeps the plain-text ``text`` field in lockstep with the structured fields
    at every build site, so the two can't drift apart. One part's build counts
    as one usable part.
    """
    return StructuredSummary(
        summary_type,
        lead,
        points,
        sections,
        _render_structured(summary_type, lead, points, sections),
        parts_total=1,
        parts_failed=0,
        cut_short=False,
        degraded_reason=None,
    )


def _is_empty_structured(summary: StructuredSummary) -> bool:
    """True when a built summary has no usable content (triggers fallback)."""
    if summary.summary_type == SUMMARY_TYPE_STRUCTURED:
        return not (summary.sections and any(summary.sections.values()))
    return not summary.points


class _Unusable(NamedTuple):
    """Why a JSON step's answer gave nothing to use."""

    reason: DegradedReason
    cause: str  # what the log names: the class, and for an error its exception's class


def _usable(
    answer: dict[str, object] | _Unusable, summary_type: str, text: str, base: int, asked: _Asked
) -> StructuredSummary | _Unusable:
    """A single pass's or a map part's answer built over ``text``, or why it is unusable."""
    if isinstance(answer, _Unusable):
        return answer
    built = _build_structured(answer, summary_type, text, base, asked)
    return _Unusable("empty", "empty") if _is_empty_structured(built) else built


@dataclass(frozen=True)
class _PoolEntry:
    """One line of the consolidation pool, from unit ``part``: a map part, or a group.

    ``section`` is a Structured entry's section, ``"CONCLUSIONS"`` for a
    conclusion; ``context`` marks a failed part's prose or a group's lead.
    Conclusions and context are never selected: only points can be.
    """

    part: int
    point: SummaryPoint
    section: str | None = None
    context: bool = False

    @property
    def is_point(self) -> bool:
        """Whether consolidation may choose this entry, given enough cited points."""
        return not self.context and self.section != "CONCLUSIONS"


@dataclass(frozen=True)
class _Pool:
    """What consolidation chooses from: every part's map answer, in document order."""

    entries: list[_PoolEntry]
    selectable: list[int]  # the entry index of each pool id, in pool order
    leads: list[str | None]  # each part's Detailed lead; None for a failed part

    def first_lead(self) -> str | None:
        """The first part's non-empty lead."""
        return next((lead for lead in self.leads if lead), None)

    def pick(self, section: str | None, n: int, chosen: Sequence[int] = ()) -> list[int]:
        """``n`` more of ``section``'s candidates by the deterministic pick, none of ``chosen``.

        The candidates are the selectable points of ``section`` (``None`` for
        Detailed), or for ``"CONCLUSIONS"`` the conclusions. The parts (or
        groups) are the units, failed ones included, so positions follow the
        document.
        """
        candidates = range(len(self.entries)) if section == "CONCLUSIONS" else self.selectable
        units: list[list[int]] = [[] for _ in self.leads]
        for index in candidates:
            entry = self.entries[index]
            if entry.section == section and not entry.context and index not in chosen:
                units[entry.part].append(index)
        return _deterministic_pick(units, n)

    def points(self, indices: Sequence[int]) -> list[SummaryPoint]:
        """The pool's own points at ``indices``, in pool order."""
        return [self.entries[index].point for index in sorted(indices)]


def _selectable(entries: Sequence[_PoolEntry], points: int) -> list[int]:
    """The entries consolidation may choose, in pool order.

    Cited points always. A group's uncited points only while its cited ones
    number fewer than it keeps: ``points`` for Detailed, ``SECTION_POINT_MAX``
    for each Structured section.
    """
    groups: dict[str | None, list[int]] = {}
    for index, entry in enumerate(entries):
        if entry.is_point:
            groups.setdefault(entry.section, []).append(index)
    chosen: list[int] = []
    for section, members in groups.items():
        cited = [index for index in members if entries[index].point.citation is not None]
        keeps = points if section is None else SECTION_POINT_MAX
        chosen.extend(members if len(cited) < keeps else cited)
    return sorted(chosen)


def _build_pool(
    mapped: Sequence[StructuredSummary | str], points: int, *, leads_as_context: bool = False
) -> _Pool:
    """The pool over each unit's answer, or its prose partial when a part's map failed.

    Entries are in document order: by unit, then in the order the answer
    returned them. A Structured unit's points carry their section. A group's
    answer passes ``leads_as_context``, so its Detailed lead stays in view.
    """
    entries: list[_PoolEntry] = []
    leads: list[str | None] = []
    for part, answer in enumerate(mapped):
        if isinstance(answer, str):
            leads.append(None)
            if answer:
                entries.append(_PoolEntry(part, SummaryPoint(answer), context=True))
            continue
        leads.append(answer.lead)
        if leads_as_context and answer.lead:
            entries.append(_PoolEntry(part, SummaryPoint(answer.lead), context=True))
        if answer.sections is None:
            entries.extend(_PoolEntry(part, point) for point in answer.points)
            continue
        entries.extend(
            _PoolEntry(part, point, name)
            for name in _STRUCTURED_SECTIONS
            for point in answer.sections.get(name, [])
        )
    return _Pool(entries, _selectable(entries, points), leads)


def _render_pool(pool: _Pool) -> str:
    """One line per entry, in document order; only selectable points carry an id.

    ``[id] text`` (Detailed), ``[id] SECTION: text`` (Structured), and
    ``context: text`` for everything else. Quotes never enter the pool.
    """
    ids = {index: pool_id for pool_id, index in enumerate(pool.selectable)}
    lines: list[str] = []
    for index, entry in enumerate(pool.entries):
        text = " ".join(entry.point.text.split())
        pool_id = ids.get(index)
        if pool_id is None:
            lines.append(f"context: {text}")
        elif entry.section is None:
            lines.append(f"[{pool_id}] {text}")
        else:
            lines.append(f"[{pool_id}] {entry.section}: {text}")
    return "\n".join(lines)


def _nearest_unit(queues: Sequence[Sequence[int]], position: int) -> int | None:
    """The unit nearest ``position`` that still has a candidate, the earlier on a tie."""
    for distance in range(len(queues)):
        for unit in (position - distance, position + distance):
            if 0 <= unit < len(queues) and queues[unit]:
                return unit
    return None


def _deterministic_pick(units: Sequence[Sequence[int]], n: int) -> list[int]:
    """Up to ``n`` of the units' candidates, spread from the first unit to the last.

    Position i of n falls on unit ⌊i·(m - 1)/(n - 1) + ½⌋ of m: the first, the
    last and evenly between. Each position takes its unit's first candidate not
    yet taken, else the nearest unit's that has one. Candidates are pool
    indices, so the sorted result is in pool order.
    """
    queues = [list(unit) for unit in units]
    last = len(queues) - 1
    taken: list[int] = []
    for i in range(n):
        position = 0 if n == 1 else (2 * i * last + n - 1) // (2 * (n - 1))
        unit = _nearest_unit(queues, position)
        if unit is None:
            break
        taken.append(queues[unit].pop(0))
    return sorted(taken)


def _valid_ids(
    value: object, pool: _Pool, section: str | None, limit: int, taken: set[int]
) -> list[int]:
    """The entry indices of ``value``'s valid ids, first occurrence kept, at most ``limit``.

    An id outside the selectable set, already ``taken``, or of another section
    is dropped. Each kept index is added to ``taken``.
    """
    if not isinstance(value, list):
        return []
    kept: list[int] = []
    for item in cast("list[object]", value):
        if len(kept) == limit:
            break
        if isinstance(item, bool) or not isinstance(item, int):
            continue
        if not 0 <= item < len(pool.selectable):
            continue
        index = pool.selectable[item]
        if index not in taken and pool.entries[index].section == section:
            taken.add(index)
            kept.append(index)
    return kept


def _spare(
    indices: Sequence[int], picked: Sequence[int], cited: set[int], thirds: Mapping[int, int]
) -> int | None:
    """The one of ``indices`` that ``picked`` can lose with no third losing its point.

    A cited point goes only where another cited one holds its third. Uncited
    points go first, then the last chosen; ``None`` when every one is needed.
    """
    free = [
        index
        for index in indices
        if any(
            thirds[other] == thirds[index] and (other in cited or index not in cited)
            for other in picked
            if other != index
        )
    ]
    return min(reversed(free), key=cited.__contains__, default=None)


def _spread(pool: _Pool, chosen: dict[str | None, list[int]], req: "_Request") -> None:
    """Make ``chosen`` reach every third of the document that the pool has a cited point in.

    The model favours the first parts whatever its prompt says. For a third it
    left out, the pool's first cited point there takes the place of a choice
    its section can spare, or joins a section that needs all it has. A full
    section can always spare one: it holds at least as many points as there are
    thirds, and one third has none. Sections are tried last to first: a purpose
    stands at the beginning of most documents, so PURPOSE changes last.
    """
    entries = pool.entries
    thirds = {index: req.thirds[id(entries[index].point)] for index in pool.selectable}
    cited = {index for index in pool.selectable if entries[index].point.citation is not None}
    for third in range(_THIRDS):
        picked = [index for indices in chosen.values() for index in indices]
        if any(index in cited and thirds[index] == third for index in picked):
            continue
        reaching = [index for index in pool.selectable if index in cited and thirds[index] == third]
        found = next(
            (i for name in reversed(chosen) for i in reaching if entries[i].section == name), None
        )
        if found is None:
            continue
        indices = chosen[entries[found].section]
        # Counting the new point frees an uncited choice of its own third.
        spare = _spare(indices, [*picked, found], cited, thirds)
        if spare is None:
            indices.append(found)
        else:
            indices[indices.index(spare)] = found
        req.spread += 1


def _consolidated_detailed(
    answer: dict[str, object], pool: _Pool, req: "_Request"
) -> StructuredSummary | None:
    """Detailed consolidation's choice, topped up to N and spread; ``None`` with no valid id."""
    points = req.point_count
    chosen = _valid_ids(answer.get("select"), pool, None, points, set())
    if not chosen:
        return None
    chosen += pool.pick(None, points - len(chosen), chosen)
    _spread(pool, {None: chosen}, req)
    lead = answer.get("lead")
    lead = lead.strip() if isinstance(lead, str) else ""
    return _make_structured(
        SUMMARY_TYPE_DETAILED, lead or pool.first_lead(), pool.points(chosen), None
    )


def _consolidated_structured(
    answer: dict[str, object], pool: _Pool, req: "_Request"
) -> StructuredSummary | None:
    """Structured consolidation's choice, spread; ``None`` with no valid id and no conclusion.

    Each section keeps what was selected, but for the points the spread
    changes. No written conclusion falls back to the deterministic pick over
    the map conclusions.
    """
    found = answer.get("sections")
    raw = cast("dict[str, object]", found) if isinstance(found, dict) else {}
    taken: set[int] = set()
    chosen: dict[str | None, list[int]] = {
        name: _valid_ids(raw.get(name), pool, name, SECTION_POINT_MAX, taken)
        for name in _STRUCTURED_SECTIONS[:-1]
    }
    written = answer.get("conclusions")
    items = cast("list[object]", written) if isinstance(written, list) else []
    conclusions = [
        SummaryPoint(item.strip()) for item in items if isinstance(item, str) and item.strip()
    ][:CONCLUSIONS_MAX]
    if not conclusions and not taken:
        return None
    _spread(pool, chosen, req)
    sections = {name: pool.points(chosen[name]) for name in _STRUCTURED_SECTIONS[:-1]}
    sections["CONCLUSIONS"] = conclusions or pool.points(pool.pick("CONCLUSIONS", CONCLUSIONS_MAX))
    return _make_structured(SUMMARY_TYPE_STRUCTURED, None, [], sections)


def _joined(partials: Sequence[str]) -> str:
    """Prose partials as one text, in order, a blank line apart."""
    return "\n\n".join(partials)


def _degraded(
    summary_type: str, prose: "_Completion", parts_total: int, reason: DegradedReason
) -> StructuredSummary:
    """The prose result of a request whose every part was unusable: F1's or FS's completion."""
    return StructuredSummary(
        summary_type,
        prose.text or None,
        [],
        None,
        prose.text,
        parts_total=parts_total,
        parts_failed=parts_total,
        cut_short=prose.finish_reason == "length",
        degraded_reason=reason,
    )


def _result_points(result: StructuredSummary) -> list[SummaryPoint]:
    """Every point of ``result``: Detailed's points, or each section's in turn."""
    sections = result.sections or {}
    return [*result.points, *(point for points in sections.values() for point in points)]


def _log_pipeline(req: "_Request", summary_type: str, result: StructuredSummary | None) -> None:
    """The request's one summary line, counts only; ``result`` is None when the run raised."""
    points = _result_points(result) if result is not None else []
    cited = sum(1 for point in points if point.citation is not None)
    degraded = result.degraded_reason if result is not None else None
    log_info(
        f"pipeline type={summary_type} parts={req.parts_total} "
        f"parts_failed={req.parts_failed} pool={req.pool} selectable={req.selectable} "
        f"cited={cited} consolidation={req.consolidation} levels={req.levels} "
        f"degraded={degraded or 'none'} points={len(points)} spread={req.spread}"
    )


def _picked(pool: _Pool, summary_type: str, points: int) -> StructuredSummary:
    """The whole result by the deterministic pick, when consolidation gave nothing usable."""
    if summary_type == SUMMARY_TYPE_DETAILED:
        chosen = pool.pick(None, points)
        return _make_structured(SUMMARY_TYPE_DETAILED, pool.first_lead(), pool.points(chosen), None)
    sections = {
        name: pool.points(
            pool.pick(name, CONCLUSIONS_MAX if name == "CONCLUSIONS" else SECTION_POINT_MAX)
        )
        for name in _STRUCTURED_SECTIONS
    }
    return _make_structured(SUMMARY_TYPE_STRUCTURED, None, [], sections)


class _Completion(NamedTuple):
    """One completion's text and why it ended; ``None`` when the backend did not say."""

    text: str
    finish_reason: str | None


def _spoken(prose: _Completion) -> _Completion:
    """``prose``, all there is of a request or of a group of its parts, unless it is empty.

    Raises:
        RuntimeError: It is: what it stands for would be gone without a word.
    """
    if not prose.text:
        raise RuntimeError(_NO_ANSWER_MESSAGE)
    return prose


@dataclass
class _Answer:
    """What one completion has returned so far; the stats read it even when it fails."""

    content: str = ""
    finish_reason: str | None = None
    usage: CompletionUsage | None = None
    # Called once, when a streamed completion's first content arrives.
    on_first_token: Callable[[], None] | None = None


def _completion_options(
    step: str, max_tokens: int, seed: int, schema: dict[str, object] | None
) -> dict[str, object]:
    """The keyword arguments of one step's completion: sampling, seed, budget, JSON format."""
    is_json = step in _JSON_STEPS
    options: dict[str, object] = {**(_JSON_SAMPLING if is_json else _PROSE_SAMPLING)}
    if seed >= 1:
        options["temperature"] = _REGENERATE_TEMPERATURE
    options.update(seed=seed, max_tokens=max_tokens)
    if is_json:
        response_format: dict[str, object] = {"type": "json_object"}
        if schema is not None:
            response_format["schema"] = schema
        options["response_format"] = response_format
    return options


@dataclass
class _Request:
    """One summary request's state, created by the entry point and passed to every step.

    Nothing of a request lives on the ``Summarizer``, so no step can read another
    request's cancel check or language.
    """

    # The caller's request until the runner resolves it, once, before the first completion.
    language: str
    seed: int = 0
    should_cancel: Callable[[], bool] | None = None
    # Characters stripped from the start of the caller's text; citations add them back.
    offset: int = 0
    length: int = 0  # characters of the caller's text, which citations index
    parts_total: int = 1
    parts_failed: int = 0  # parts that gave no usable answer so far
    point_count: int = MAP_POINT_COUNT  # N: the points a Detailed single pass asks for
    stats: _RunStatsAccumulator = field(default_factory=_RunStatsAccumulator)
    on_progress: Callable[[SummaryProgress], None] | None = None
    # Calls planned: one per part, plus the reduce or consolidation call when
    # there are several; each PP, CG, F1, FR and extra BR call adds one.
    steps: int = 1
    finished: int = 0  # calls finished
    # What the request line reports: the first consolidation pool's size and
    # selectable points, how the points were chosen, and the levels run.
    pool: int = 0
    selectable: int = 0
    consolidation: str = "none"
    levels: int = 0
    # Points the code brought into a consolidation's choice for a third it left out.
    spread: int = 0
    # The third of the document each map point stands in, by the point's id():
    # consolidation hands the same objects on through every level.
    thirds: dict[int, int] = field(default_factory=dict)

    def emit(self, stage: str) -> None:
        """Send the caller where the request is, if it asked."""
        if self.on_progress is not None:
            self.on_progress(SummaryProgress(stage, self.finished, self.steps))


_Self = TypeVar("_Self")
_Options = ParamSpec("_Options")


def _rendered_as_text(
    entry: Callable[Concatenate[_Self, _Options], StructuredSummary],
) -> Callable[Concatenate[_Self, _Options], str]:
    """The plain-text entry point of ``entry``: the same request, its ``.text``.

    It runs no step of its own, so each type keeps one definition, and the
    keyword options are written once, on ``entry``.
    """

    def summarize(self: _Self, /, *args: _Options.args, **kwargs: _Options.kwargs) -> str:
        """The plain-text rendering of ``summarize_structured``'s result for the same request."""
        return entry(self, *args, **kwargs).text

    return summarize


@final
class Summarizer:
    """Handles text summarization using the local LLM."""

    # The open request; a class default so every instance starts without one.
    _request: _Request | None = None
    # A thread count set since the last request began; the next one applies it.
    _pending_threads: int | None = None

    def __init__(
        self, model_path: Path, *, facts: GgufFacts, n_ctx: int, plan: ComputePlan
    ) -> None:
        """Initialize the summarizer with a model; build it through ``summarizer_factory``.

        Args:
            model_path: Path to the GGUF model file
            facts: The file's header facts, read before the load.
            n_ctx: The resolved context window. Documents longer than this
                are summarized via map-reduce chunking.
            plan: The compute plan: device, layers, threads and flash
                attention all come from it, never from the caller.

        Raises:
            ValueError: ``n_ctx`` is below ``N_CTX_FLOOR``, where the step budgets
                leave a step no room; checked before the model is built.
            IncompatibleModelError: The file's chat template cannot serve a
                summary with thinking off; checked before any weights load.
        """
        if n_ctx < N_CTX_FLOOR:
            msg = f"n_ctx {n_ctx} is below the floor of {N_CTX_FLOOR} tokens"
            raise ValueError(msg)
        # Through ``object``: a module and a protocol share no declared members.
        lib = cast("_LlamaCpp", cast("object", native.load_llama_cpp()))
        chat_format = lib.llama_chat_format
        verdict = check_render(facts, chat_format=chat_format)
        formatter = build_chat_formatter(
            facts, merge_system=verdict == "merge_system", chat_format=chat_format
        )
        handler = chat_format.chat_formatter_to_chat_completion_handler(formatter)

        self.facts = facts
        self.n_ctx = n_ctx
        self.plan = plan
        # Every runtime reach into the library goes through the package this
        # process selected, never a fresh import.
        self._llama: _LlamaCpp = lib

        log_info("Initializing Summarizer")
        log_info(f"Model path: {model_path}")
        log_info(f"Context window: {n_ctx} tokens")
        log_debug(f"Memory before loading: {get_memory_usage_mb()} MB")

        start_time = time.time()

        self.llm: ChatModel | None = lib.Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=plan.n_threads,
            n_threads_batch=plan.n_threads_batch,
            n_gpu_layers=plan.n_gpu_layers,
            main_gpu=plan.main_gpu,
            split_mode=LLAMA_SPLIT_MODE_NONE,
            flash_attn=plan.flash_attn,
            chat_handler=handler,
            verbose=False,
        )

        load_time = time.time() - start_time
        log_info(f"Model loaded successfully in {load_time:.2f}s")
        log_debug(f"Memory after loading: {get_memory_usage_mb()} MB")
        # ctypes callback objects must stay strongly referenced while llama.cpp
        # owns the callback pointer. These are cleared after each completion.
        self._llama_abort_callback: object | None = None
        self._llama_abort_callback_user_data: ctypes.c_void_p | None = None

    def warm_up(self) -> None:
        """Run short completions of fixed prompts, clearing the context after each.

        A GPU compiles its kernels on first use; paying that here keeps it out
        of the first summary. The prompts are fixed, never document text.

        Raises:
            RuntimeError: The summarizer is closed.
        """
        llm = self.llm
        if llm is None:
            raise RuntimeError(_CLOSED_MESSAGE)
        unit = llm.tokenize(_WARM_UP_TEXT, add_bos=False)
        # Through ``object``: the chat protocol does not declare the raw completion.
        raw = cast("_WarmUpModel", cast("object", llm))
        for length in _WARM_UP_PROMPTS:
            _ = raw.create_completion(prompt=(unit * length)[:length], max_tokens=2)
            llm.reset()

    def set_threads(self, n: int) -> None:
        """Use ``n`` threads from the next request on, with no reload; safe from any thread."""
        self._pending_threads = n

    def _apply_pending_threads(self) -> None:
        """Set a thread count changed since the last request, on the thread running this one."""
        n = self._pending_threads
        if n is None:
            return
        self._pending_threads = None
        set_n_threads = _binding(self._llama.llama_cpp, "llama_set_n_threads")
        ctx = self._llama_context()
        if set_n_threads is None or ctx is None:
            log_warning(f"threads not set to {n}: this build cannot change them live")
            return
        _ = set_n_threads(ctx, n, n)
        log_info(f"threads set to {n}")

    def _llama_context(self) -> object | None:
        """Return the low-level llama_context pointer, if this backend exposes it."""
        llm = self.llm
        if llm is None:
            return None
        try:
            ctx = cast("object | None", getattr(llm, "ctx", None))
        except Exception as exc:  # the optional binding varies by build
            logger = get_logger()
            logger.debug("Unable to read llama ctx property: %s", exc, exc_info=True)
            ctx = None
        if ctx is not None:
            return ctx
        try:
            internal_ctx: object = getattr(llm, "_ctx", None)
            if internal_ctx is not None:
                ctx = cast("object | None", getattr(internal_ctx, "ctx", None))
        except Exception as exc:  # the optional binding varies by build
            logger = get_logger()
            logger.debug("Unable to read llama _ctx property: %s", exc, exc_info=True)
            return None
        return ctx

    def _install_llama_abort_callback(self, check: Callable[[], bool]) -> bool:
        """Ask llama.cpp to abort the active decode when ``check`` turns true.

        This reaches into llama-cpp-python's optional low-level binding. If the
        package, callback type, setter, or context pointer is unavailable, the
        existing streaming cancellation path remains in force.
        """
        try:
            llama_cpp = self._llama.llama_cpp
        except Exception as exc:  # the optional binding varies by build
            logger = get_logger()
            logger.debug("llama abort callback unavailable: %s", exc, exc_info=True)
            return False

        set_abort_callback = _binding(llama_cpp, "llama_set_abort_callback")
        callback_type = _binding(llama_cpp, "ggml_abort_callback")
        ctx = self._llama_context()
        if not callable(set_abort_callback) or not callable(callback_type) or ctx is None:
            return False

        def abort_callback(_: object) -> bool:
            try:
                return bool(check())
            except Exception:
                # Runs inside llama.cpp's decode loop: an exception must not reach C.
                logger = get_logger()
                logger.debug("Cancel check raised inside llama abort callback", exc_info=True)
                return False

        c_callback = callback_type(abort_callback)
        user_data = ctypes.c_void_p()
        self._llama_abort_callback = c_callback
        self._llama_abort_callback_user_data = user_data
        try:
            _ = set_abort_callback(ctx, c_callback, user_data)
        except Exception as exc:  # the optional binding varies by build
            self._llama_abort_callback = None
            self._llama_abort_callback_user_data = None
            logger = get_logger()
            logger.debug("Unable to install llama abort callback: %s", exc, exc_info=True)
            return False
        return True

    def _clear_llama_abort_callback(self) -> None:
        """Remove any callback installed by ``_install_llama_abort_callback``."""
        if getattr(self, "_llama_abort_callback", None) is None:
            return
        try:
            llama_cpp = self._llama.llama_cpp
            set_abort_callback = _binding(llama_cpp, "llama_set_abort_callback")
            callback_type = _binding(llama_cpp, "ggml_abort_callback")
            ctx = self._llama_context()
            if callable(set_abort_callback) and callable(callback_type) and ctx is not None:
                _ = set_abort_callback(ctx, callback_type(), ctypes.c_void_p())
        except Exception as exc:  # the optional binding varies by build
            logger = get_logger()
            logger.debug("Unable to clear llama abort callback: %s", exc, exc_info=True)
        finally:
            self._llama_abort_callback = None
            self._llama_abort_callback_user_data = None

    @contextmanager
    def _llama_abort_callback_guard(self, check: Callable[[], bool]) -> Generator[None, None, None]:
        """Temporarily install llama.cpp decode cancellation for one completion."""
        installed = self._install_llama_abort_callback(check)
        try:
            yield
        finally:
            if installed:
                self._clear_llama_abort_callback()

    def _complete(
        self,
        req: _Request,
        step: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        schema: dict[str, object] | None = None,
    ) -> _Completion:
        """One chat completion of ``step``, the one place the model is asked anything.

        It checks the request's cancel flag first, then passes the step's path
        sampling, the request's seed and ``max_tokens`` explicitly, and a JSON
        step's ``response_format``, so no value falls to a library default. When
        a cancel-check is active (the GUI Stop path) the response is streamed
        and a llama.cpp abort callback is installed so prompt processing and
        generation can both stop soon after the flag is set.
        ``create_chat_completion`` has no stopping_criteria parameter, so these
        hooks are layered around the chat call instead.
        Otherwise a single blocking call is used.

        The whole answer passes ``strip_reasoning`` on its way out, so no caller
        sees a reasoning block; the stats keep the raw answer, because the model
        spent its time on all of it.

        Raises:
            ThinkingOutputError: The answer was only reasoning, or left a
                reasoning block open. A JSON step falls back to prose on it; a
                prose step fails the request.
        """
        llm = self.llm
        if llm is None:
            raise RuntimeError(_CLOSED_MESSAGE)
        check = req.should_cancel
        _raise_if_cancelled(check)
        stage = _STEP_STAGES[step]
        req.emit(stage)
        options = _completion_options(step, max_tokens, req.seed, schema)
        before = self.perf_snapshot()
        answer = _Answer()
        if stage == "reading":
            answer.on_first_token = lambda: req.emit("writing")
        try:
            if check is None:
                response = llm.create_chat_completion(messages=messages, stream=False, **options)
                choice = response["choices"][0]
                answer.finish_reason = choice.get("finish_reason")
                answer.usage = response.get("usage")
                answer.content = str(choice["message"].get("content") or "")
            else:
                self._stream_completion(llm, messages, options, check, answer)
        finally:
            req.finished += 1
            self._record_call(req.stats, before, answer)
        if answer.finish_reason == "length":
            log_warning(f"completion hit max_tokens ({step}, {max_tokens} tokens)")
        return _Completion(strip_reasoning(answer.content).strip(), answer.finish_reason)

    def _stream_completion(
        self,
        llm: ChatModel,
        messages: list[dict[str, str]],
        options: dict[str, object],
        check: Callable[[], bool],
        answer: _Answer,
    ) -> None:
        """Stream one completion into ``answer``, stopping when ``check`` turns true.

        The finish reason is the last non-null one: llama-cpp-python sends it on
        the final chunk only.
        """
        try:
            with self._llama_abort_callback_guard(check):
                for chunk in llm.create_chat_completion(messages=messages, stream=True, **options):
                    _raise_if_cancelled(check)
                    choice = chunk["choices"][0]
                    answer.finish_reason = choice.get("finish_reason") or answer.finish_reason
                    delta = (choice.get("delta") or {}).get("content")
                    if delta:
                        if not answer.content and answer.on_first_token is not None:
                            answer.on_first_token()
                        answer.content += delta
                _raise_if_cancelled(check)
        except SummarizationCancelledError:
            raise
        except Exception as exc:
            if check():
                raise SummarizationCancelledError from exc
            raise

    def perf_snapshot(self) -> _PerfSnapshot | None:
        """llama.cpp's perf counters now, or ``None`` when the backend has none."""
        ctx = self._llama_context()
        if ctx is None:
            return None
        try:
            llama_cpp = self._llama.llama_cpp
            perf_context = _binding(llama_cpp, "llama_perf_context")
            if not callable(perf_context):
                return None
            data = cast("_PerfCounters", perf_context(ctx))
            return _PerfSnapshot(
                int(data.n_p_eval),
                int(data.n_eval),
                float(data.t_p_eval_ms),
                float(data.t_eval_ms),
            )
        except Exception as exc:  # the optional binding varies by build
            logger = get_logger()
            logger.debug("llama perf counters unavailable: %s", exc, exc_info=True)
            return None

    def _record_call(
        self, stats: _RunStatsAccumulator, before: _PerfSnapshot | None, answer: _Answer
    ) -> None:
        """Add one completion to the request's stats."""
        # Runs in _complete's finally: raising here would mask the call's own error.
        try:
            after = self.perf_snapshot() if before is not None else None
            perf = _perf_delta(before, after) if before is not None and after is not None else None
            usage = answer.usage
            usage_prompt = usage.get("prompt_tokens") if isinstance(usage, dict) else None
            n_tokens: object = getattr(self.llm, "n_tokens", None)
            content = answer.content
            stats.add_call(
                finish_reason=answer.finish_reason,
                perf=perf,
                usage_prompt_tokens=usage_prompt if isinstance(usage_prompt, int) else None,
                n_tokens_after=n_tokens if isinstance(n_tokens, int) else None,
                count_generated=lambda: self._count_tokens(content) if content else 0,
            )
        except Exception:
            logger = get_logger()
            logger.debug("Unable to record run stats", exc_info=True)

    def _count_tokens(self, text: str) -> int:
        """Tokens ``text`` occupies in this model's context window."""
        if self.llm is None:
            raise RuntimeError(_CLOSED_MESSAGE)
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False))

    def chunks_within(
        self,
        text: str,
        budget_tokens: int,
        split: Callable[[str, int], list[tuple[str, int]]],
    ) -> list[tuple[str, int]]:
        """Cut ``text`` into ``(chunk, offset)`` pieces of at most ``budget_tokens`` each.

        Characters per token vary ~2.6x between English and Chinese, so no
        fixed ratio fits both: the character budget handed to ``split`` comes
        from this text's measured density, and any piece still over budget is
        cut again at its own density. Each cut is below ``len(text)``, so this
        terminates.
        """
        tokens = self._count_tokens(text)
        if tokens <= budget_tokens:
            return [(text, 0)]
        max_chars = max(int(len(text) * budget_tokens / tokens * _CHUNK_HEADROOM), 1)
        pieces: list[tuple[str, int]] = []
        for chunk, base in split(text, max_chars):
            pieces.extend(
                (piece, base + offset)
                for piece, offset in self.chunks_within(chunk, budget_tokens, split)
            )
        return pieces

    def summarize_structured(
        self,
        text: str,
        summary_type: str = SUMMARY_TYPE_DETAILED,
        *,
        should_cancel: Callable[[], bool] | None = None,
        language: str = LANGUAGE_AUTO,
        seed: int = 0,
        on_progress: Callable[[SummaryProgress], None] | None = None,
    ) -> StructuredSummary:
        """Summarize ``text`` in one request: the result every surface shows.

        Detailed and Structured are discrete points, each carrying a
        ``SourceSpan`` citation when its model-emitted quote can be re-located in
        the source (offsets into the caller's exact text), otherwise ``None``:
        citations are never fabricated. Brief is one plain paragraph. When every
        part's JSON is unusable the result degrades to a prose summary. A part
        whose Brief answer is empty is left out and counted in ``parts_failed``.

        Args:
            text: The document's text.
            summary_type: One of ``SUMMARY_TYPES``. An unknown value runs as
                "detailed", and the result says so.
            should_cancel: Checked before every model call and during each
                streamed one; returning true stops the run with
                ``SummarizationCancelledError``, whose ``result`` says what the
                run had done.
            language: Output language. ``LANGUAGE_AUTO`` (the default) detects
                the document's language once, before the first model call, and
                names it to every step; if none is detected, the model is told to
                match the document. Any other name pins the summary to that
                language.
            seed: Every completion's sampling seed. 0 also resets the model's
                cache once before the first completion, so a request repeats its
                summary; n >= 1 (Regenerate) keeps the warm cache and samples
                hotter, so the summary is worded anew.
            on_progress: Called before every model call, and at a streamed
                call's first token, with the calls finished and planned.

        Raises:
            RuntimeError: The summarizer is closed, a request is already running on it, or
                the model answered with no text at all.
        """
        req = _Request(language, seed, should_cancel, on_progress=on_progress)
        return self._run_request(text, summary_type, req)

    summarize = _rendered_as_text(summarize_structured)

    def _run_request(self, text: str, summary_type: str, req: _Request) -> StructuredSummary:
        """The one request both entry points run; ``req`` holds the caller's options.

        Before the first model call, in order: the language is resolved once,
        a GPU plan's crash marker is written, a pending thread count is set,
        the text is stripped and cut into parts, the seed rule is applied, and
        the request's stats are opened. The one handler below attaches a
        stopped run's counts to the cancellation and re-raises it; every exit
        logs the request's line.
        """
        llm = self.llm
        if llm is None:
            raise RuntimeError(_CLOSED_MESSAGE)
        if self._request is not None:
            raise RuntimeError(_BUSY_MESSAGE)
        if summary_type not in SUMMARY_TYPES:
            summary_type = SUMMARY_TYPE_DETAILED
        req.language, _ = _resolve_output_language(req.language, text)
        req.offset = len(text) - len(text.lstrip())
        req.length = len(text)
        self._request = req
        result: StructuredSummary | None = None
        try:
            # One crash marker for the whole request, however many model calls
            # it makes: a marker left behind means this request died mid-call.
            with gpu_call_guard(self.plan):
                self._apply_pending_threads()
                stripped = text.strip()
                tokens = self._count_tokens(stripped)
                req.point_count = detailed_point_count(tokens)
                parts = self._cut(stripped, summary_type, tokens, req.point_count)
                req.parts_total = len(parts)
                req.steps = 1 if len(parts) == 1 else len(parts) + 1
                if req.seed == 0:
                    llm.reset()
                # Opened after the reset: re-reading the cold cache is the request's
                # cost, the reset itself is not.
                req.stats = _RunStatsAccumulator()
                result = self._run_steps(req, stripped, summary_type, parts)
        except SummarizationCancelledError as exc:
            exc.result = CancelledRun(
                language=req.language,
                parts_total=req.parts_total,
                parts_failed=req.parts_failed,
                run_stats=req.stats.finish(),
            )
            raise
        else:
            return replace(result, run_stats=req.stats.finish(), language=req.language)
        finally:
            self._request = None
            _log_run_stats(req.stats.finish())
            _log_pipeline(req, summary_type, result)

    def _max_tokens(self, step: str, summary_type: str, n: int) -> int:
        """Step ``step``'s output budget: its own, capped so the window keeps room for input.

        ``n`` is the number of points a Detailed single pass asks for.
        """
        if (step, summary_type) == ("J1", SUMMARY_TYPE_DETAILED):
            wanted = _TOKENS_PER_POINT * (n + 1)
        else:
            wanted = _STEP_OUTPUT_TOKENS[step, summary_type]
        return min(wanted, self.n_ctx - _scaffold_tokens(step) - _MIN_CHUNK_TOKENS)

    def _input_budget(self, step: str, summary_type: str, n: int) -> int:
        """Document tokens step ``step``'s prompt has room for, beside its scaffold and output."""
        return self.n_ctx - _scaffold_tokens(step) - self._max_tokens(step, summary_type, n)

    def _cut(self, text: str, summary_type: str, tokens: int, n: int) -> list[tuple[str, int]]:
        """The request's parts, ``(text, offset)``, of a ``tokens``-token text.

        One part when the document fits its single pass, which asks for ``n``
        points. Otherwise parts are cut at the map step's budget, and a document
        that fits one map part is halved: a document too long for its single
        pass always gets two map calls, never one map call over the whole text.
        """
        if summary_type == SUMMARY_TYPE_BRIEF:
            single, map_step, split = "B1", "BM", _paragraph_chunks
        else:
            single, map_step, split = "J1", "JM", _split_into_chunks_with_offsets
        if tokens <= self._input_budget(single, summary_type, n):
            return [(text, 0)]
        budget = self._input_budget(map_step, summary_type, MAP_POINT_COUNT)
        if tokens <= budget:
            return _halves(text)
        return self.chunks_within(text, budget, split)

    def _run_steps(
        self, req: _Request, text: str, summary_type: str, parts: list[tuple[str, int]]
    ) -> StructuredSummary:
        """The type's steps over the request's parts."""
        if summary_type == SUMMARY_TYPE_BRIEF:
            log_info(f"Starting summarization: type={summary_type}, input_chars={len(text)}")
            prose = _spoken(self._prose(req, [chunk for chunk, _ in parts], summary_type))
            return StructuredSummary(
                SUMMARY_TYPE_BRIEF,
                prose.text or None,
                [],
                None,
                prose.text,
                parts_total=req.parts_total,
                parts_failed=req.parts_failed,
                cut_short=prose.finish_reason == "length",
                degraded_reason=None,
            )
        log_info(f"Starting structured summarization: type={summary_type}, input_chars={len(text)}")
        result = self._summarize_points(req, summary_type, parts)
        if isinstance(result, _Unusable):
            log_warning(
                f"part 1/1: structured output unusable ({result.cause}); falling back to prose"
            )
            req.steps += 1
            prose = _spoken(self._prose_once(req, "F1", text, summary_type))
            return _degraded(summary_type, prose, req.parts_total, result.reason)
        return result

    def _summarize_points(
        self, req: _Request, summary_type: str, parts: list[tuple[str, int]]
    ) -> StructuredSummary | _Unusable:
        """The JSON steps: J1 on a one-part document; JM on each part, then CT, on a longer one.

        J1 asks for the request's N points and up to ``CONCLUSIONS_MAX``
        conclusions; returns why it is unusable, for the caller's F1. When every
        part of a longer document is unusable, FS synthesizes the parts' prose
        partials: the document is never read a second time.
        """
        if len(parts) > 1:
            mapped = self._map_parts(req, summary_type, parts)
            if req.parts_failed == req.parts_total:
                log_warning("structured output unusable (all_parts); falling back to prose")
                partials = [answer for answer in mapped if isinstance(answer, str) and answer]
                prose = _spoken(self._reduce(req, partials, summary_type, ("FR", "FS")))
                return _degraded(summary_type, prose, req.parts_total, "all_parts")
            result = self._consolidate(req, summary_type, mapped)
            return replace(result, parts_total=req.parts_total, parts_failed=req.parts_failed)
        text = parts[0][0]
        n = req.point_count
        prompt = f"{_fill_counts(_json_instruction(summary_type), n)}\n\nDocument:\n{text}"
        caps = _field_caps(req.language, text)
        schema = _json_schema(summary_type, n, CONCLUSIONS_MAX, caps)
        answer = self._chat_json(req, "J1", prompt, summary_type, schema)
        built = _usable(answer, summary_type, text, req.offset, _asked(req, summary_type, n, caps))
        if isinstance(built, _Unusable):
            req.parts_failed = 1
        return built

    def _map_parts(
        self, req: _Request, summary_type: str, parts: list[tuple[str, int]]
    ) -> list[StructuredSummary | str]:
        """JM on each part, its citations at document offsets, or PP's prose where JM is unusable.

        Each part asks for ``MAP_POINT_COUNT`` points and ``MAP_CONCLUSIONS``
        conclusions. An unusable part is logged by its class and counted, and its
        prose partial joins the pool as context.
        """
        instruction = _fill_counts(_map_instruction(summary_type), MAP_POINT_COUNT, MAP_CONCLUSIONS)
        brief = _SUMMARY_INSTRUCTIONS[SUMMARY_TYPE_BRIEF]
        mapped: list[StructuredSummary | str] = []
        for i, (text, base) in enumerate(parts, 1):
            prompt = f"{instruction}\n\nDocument:\n{text}"
            caps = _field_caps(req.language, text)
            schema = _json_schema(summary_type, MAP_POINT_COUNT, MAP_CONCLUSIONS, caps)
            answer = self._chat_json(req, "JM", prompt, summary_type, schema)
            asked = _asked(req, summary_type, MAP_POINT_COUNT, caps)
            built = _usable(answer, summary_type, text, base + req.offset, asked)
            if isinstance(built, _Unusable):
                log_warning(f"part {i}/{len(parts)}: structured output unusable ({built.cause})")
                req.parts_failed += 1
                req.steps += 1
                partial = self._chat(req, "PP", f"{brief}\n\nDocument:\n{text}", summary_type)
                mapped.append(partial.text)
            else:
                mapped.append(built)
                for point in _result_points(built):
                    # An uncited point stands where its part begins.
                    start = base + req.offset if point.citation is None else point.citation.start
                    req.thirds[id(point)] = start * _THIRDS // req.length
        return mapped

    def _consolidate(
        self, req: _Request, summary_type: str, mapped: Sequence[StructuredSummary | str]
    ) -> StructuredSummary:
        """CT's choice from the pool of every part's answer, after group levels while it overflows.

        A pool too large for CT's prompt is consolidated in groups first (CG),
        level by level; a level whose pool does not shrink ends the run with
        the deterministic pick over its groups. The pool carries no quote:
        consolidation chooses points by id and never rewrites them, so every
        chosen point keeps its text and citation.
        """
        n = req.point_count
        budget = self._input_budget("CT", summary_type, n)
        units: Sequence[StructuredSummary | str] = mapped
        pool = _build_pool(mapped, n)
        req.pool, req.selectable = len(pool.entries), len(pool.selectable)
        size = self._count_tokens(_render_pool(pool))
        level = 0
        while size > budget:
            level += 1
            req.levels = level
            groups = self._groups(units, n, budget, leads_as_context=level > 1)
            units = [self._consolidate_group(req, summary_type, group, budget) for group in groups]
            pool = _build_pool(units, n, leads_as_context=True)
            shrunk = self._count_tokens(_render_pool(pool))
            log_info(
                f"consolidation level {level}: {len(groups)} groups, {size} -> {shrunk} tokens"
            )
            if shrunk >= size:
                log_warning(
                    f"consolidation level {level} did not shrink; consolidation=deterministic"
                )
                req.consolidation = "deterministic"
                # The pick replaces the planned CT: the count closes at the calls made.
                req.steps -= 1
                req.emit(_STEP_STAGES["CT"])
                return _picked(pool, summary_type, n)
            size = shrunk
        chosen = self._consolidation(req, "CT", summary_type, pool)
        req.consolidation = "deterministic" if chosen is None else "model"
        return _picked(pool, summary_type, n) if chosen is None else chosen

    def _groups(
        self,
        units: Sequence[StructuredSummary | str],
        n: int,
        budget: int,
        *,
        leads_as_context: bool,
    ) -> list[_Pool]:
        """Consecutive whole units packed greedily into pools whose rendering fits ``budget``."""
        groups: list[_Pool] = []
        start = 0
        while start < len(units):
            end = start + 1
            while end < len(units):
                wider = _build_pool(units[start : end + 1], n, leads_as_context=leads_as_context)
                if self._count_tokens(_render_pool(wider)) > budget:
                    break
                end += 1
            groups.append(_build_pool(units[start:end], n, leads_as_context=leads_as_context))
            start = end
        return groups

    def _consolidate_group(
        self, req: _Request, summary_type: str, group: _Pool, budget: int
    ) -> StructuredSummary:
        """One group's CG; the deterministic pick when a lone unit is too large for one call."""
        if self._count_tokens(_render_pool(group)) > budget:
            log_warning("consolidation group exceeds its budget; consolidation=deterministic")
            return _picked(group, summary_type, req.point_count)
        req.steps += 1
        chosen = self._consolidation(req, "CG", summary_type, group)
        return _picked(group, summary_type, req.point_count) if chosen is None else chosen

    def _consolidation(
        self, req: _Request, step: str, summary_type: str, pool: _Pool
    ) -> StructuredSummary | None:
        """One consolidation call's choice from ``pool``; None, logged, when it is unusable."""
        n = req.point_count
        if summary_type == SUMMARY_TYPE_DETAILED:
            template = _DETAILED_CONSOLIDATION_INSTRUCTION
            instruction = _fill_counts(template, min(n, len(pool.selectable)))
        else:
            instruction = _fill_counts(_STRUCTURED_CONSOLIDATION_INSTRUCTION, n)
        prompt = f"{instruction}\n\nPoints:\n{_render_pool(pool)}"
        # The lead or conclusions are written from the points, so with no language
        # named their script is the points' script, not the document's (nor
        # the rendering's Latin section labels).
        points_text = " ".join(entry.point.text for entry in pool.entries)
        schema = _consolidation_schema(summary_type, n, _field_caps(req.language, points_text))
        answer = self._chat_json(req, step, prompt, summary_type, schema)
        result: StructuredSummary | None = None
        if isinstance(answer, _Unusable):
            cause = answer.cause
        elif summary_type == SUMMARY_TYPE_DETAILED:
            result, cause = _consolidated_detailed(answer, pool, req), "empty"
        else:
            result, cause = _consolidated_structured(answer, pool, req), "empty"
        if result is None:
            log_warning(f"consolidation unusable ({cause}); consolidation=deterministic")
        return result

    def _prose(self, req: _Request, chunks: list[str], summary_type: str) -> _Completion:
        """Brief's prose: B1 on a one-part document; BM on each part, then BR levels.

        Every call keeps the request's language: the partials are not the
        document and are never detected again. A part whose answer is empty is
        logged and counted, and left out of the reduce.
        """
        if len(chunks) == 1:
            return self._prose_once(req, "B1", chunks[0], summary_type)
        log_info(f"Document exceeds context budget; summarizing in {len(chunks)} chunks")
        partials: list[str] = []
        for i, chunk in enumerate(chunks, 1):
            log_info(f"Summarizing chunk {i}/{len(chunks)} ({len(chunk)} chars)")
            partial = self._prose_once(req, "BM", chunk, summary_type).text
            if partial:
                partials.append(partial)
            else:
                log_warning(f"part {i}/{len(chunks)}: the answer was empty")
                req.parts_failed += 1
        return self._reduce(req, partials, summary_type, ("BR", "BR"))

    def _reduce(
        self, req: _Request, partials: list[str], summary_type: str, steps: tuple[str, str]
    ) -> _Completion:
        """One prose text from ``partials``: reduce levels while they overflow the last step.

        ``steps`` names the level step and the last step: BR and BR for Brief,
        FR and FS for a long document whose every part failed. A level packs
        consecutive partials greedily into groups that fit the level step, at
        least two to a group, so every level shrinks the count and the levels end.

        Raises:
            RuntimeError: There are no partials, because no part's answer held any
                text, or a group's answer held none.
        """
        if not partials:
            raise RuntimeError(_NO_ANSWER_MESSAGE)
        level_step, last_step = steps
        last_budget = self._input_budget(last_step, summary_type, req.point_count)
        group_budget = self._input_budget(level_step, summary_type, req.point_count)
        level = 0
        while len(partials) > 1 and self._count_tokens(_joined(partials)) > last_budget:
            level += 1
            req.levels = level
            groups = self._pack(partials, group_budget)
            log_info(f"reduce level {level}: {len(partials)} partials in {len(groups)} groups")
            req.steps += len(groups)
            partials = [
                _spoken(self._synthesize(req, level_step, _joined(group), summary_type)).text
                for group in groups
            ]
        return self._synthesize(req, last_step, _joined(partials), summary_type)

    def _pack(self, partials: list[str], budget: int) -> list[list[str]]:
        """Consecutive partials packed greedily into groups that fit ``budget``.

        A group takes at least ``_MIN_GROUP_PARTIALS``: within the step budgets
        two partials always fit, and a group of one would not shrink the level.
        """
        groups: list[list[str]] = []
        for partial in partials:
            if groups and (
                len(groups[-1]) < _MIN_GROUP_PARTIALS
                or self._count_tokens(_joined([*groups[-1], partial])) <= budget
            ):
                groups[-1].append(partial)
            else:
                groups.append([partial])
        return groups

    def _chat_json(
        self,
        req: _Request,
        step: str,
        user_content: str,
        summary_type: str,
        schema: dict[str, object],
    ) -> dict[str, object] | _Unusable:
        """One chat completion constrained to ``schema``, parsed; or why it gave nothing.

        Its language directive names the free-text fields the step's answer
        carries, and carries the quote clause in both turns. Its output budget
        is the step's own for ``summary_type``. Any failure of the call except a
        stop is the ``error`` class, which the step falls back from. A field that
        looped until its cap is the ``parse`` class: uncapped it left no JSON.
        """
        directive = _json_language_directive(req.language, _json_fields(step, summary_type))
        try:
            raw = self._complete(
                req,
                step,
                [
                    {"role": "system", "content": f"{_STRUCTURED_SYSTEM_PROMPT} {directive}"},
                    {"role": "user", "content": f"{user_content}\n\n{directive}"},
                ],
                max_tokens=self._max_tokens(step, summary_type, req.point_count),
                schema=schema,
            ).text
        except SummarizationCancelledError:
            raise  # a clean stop must not fall back to more inference
        except Exception as exc:
            if is_gpu_fatal_decode(exc):
                raise  # a dead GPU context fails the request, not just this part
            # The class only: an exception's message can carry document text.
            return _Unusable("error", f"error: {type(exc).__name__}")
        parsed = parse_structured_json(raw)
        if parsed is None:
            return _Unusable("parse", "parse")
        try:
            return cast("dict[str, object]", _settled(parsed, schema))
        except _LoopedError:
            return _Unusable("parse", "loop")

    def _prose_once(self, req: _Request, step: str, text: str, summary_type: str) -> _Completion:
        """Summarize text that fits within the context window in one call."""
        instruction = _fill_counts(_SUMMARY_INSTRUCTIONS[summary_type], req.point_count)
        return self._chat(req, step, f"{instruction}\n\nDocument:\n{text}", summary_type)

    def _synthesize(
        self, req: _Request, step: str, partials_text: str, summary_type: str
    ) -> _Completion:
        """Combine per-chunk summaries into one coherent summary.

        FR reduces a group of failed parts' partials as Brief does; FS asks for
        the requested type's prose shape.
        """
        kind = SUMMARY_TYPE_BRIEF if step == "FR" else summary_type
        instruction = _fill_counts(_SUMMARY_INSTRUCTIONS[kind], req.point_count)
        prompt = (
            "Below are summaries of consecutive sections of a single document. "
            "Combine them into one coherent summary, removing redundancy.\n\n"
            f"{instruction}\n\nSection summaries:\n{partials_text}"
        )
        return self._chat(req, step, prompt, summary_type)

    def _chat(self, req: _Request, step: str, user_content: str, summary_type: str) -> _Completion:
        """Run one chat completion, applying the model's own chat template.

        Using ``create_chat_completion`` (rather than a raw prompt string) lets
        llama.cpp wrap the message in whatever instruction format the loaded
        model expects, so swapping models doesn't require hand-editing prompts.

        The language directive is stated twice: in the system turn, and as the
        last line of the user turn. Keep both: an explicit language name in this
        two-copy shape is the form verified on the real model.
        """
        directive = _language_directive(req.language)
        return self._complete(
            req,
            step,
            [
                {"role": "system", "content": f"{_SYSTEM_PROMPT} {directive}"},
                {"role": "user", "content": f"{user_content}\n\n{directive}"},
            ],
            max_tokens=self._max_tokens(step, summary_type, req.point_count),
        )

    def close(self) -> None:
        """Release the underlying llama.cpp model.

        Safe to call multiple times. After close(), `summarize()` raises;
        instantiate a new Summarizer to reload. Prefer this to relying on
        `__del__`, which is unreliable during interpreter shutdown and waits for
        every other reference to the model (a wrapper, a cycle) to go.
        """
        self._clear_llama_abort_callback()
        llm = self.llm
        if llm is None:
            return
        self.llm = None
        # ``Llama.close()`` frees the weights and context now; stand-ins may lack it.
        close = cast("object", getattr(llm, "close", None))
        if callable(close):
            _ = close()

    def __enter__(self) -> "Summarizer":
        """Return the summarizer; leaving the block closes it."""
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Close the summarizer, freeing the model."""
        self.close()


def summarizer_factory(record: ModelRecord, plan: ComputePlan, n_ctx: int) -> Summarizer:
    """Build the model a record describes, with the plan's threads and GPU offload.

    The one place the native model is constructed: the GUI, the CLI and the dev
    runner all come through here.

    Args:
        record: The model file and its header facts.
        plan: How the load uses the machine.
        n_ctx: The resolved context window.

    Returns:
        The loaded summarizer.

    Raises:
        ValueError: The record has no header facts (the file is missing or refused).
    """
    if record.facts is None:
        msg = f"{record.name} cannot be loaded: {record.refusal or 'model file missing'}"
        raise ValueError(msg)
    return Summarizer(record.path, facts=record.facts, n_ctx=n_ctx, plan=plan)
