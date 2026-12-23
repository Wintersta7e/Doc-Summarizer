# SPDX-License-Identifier: MIT
"""The faithfulness judge's fixed prompt, its claims, their evidence and its verdicts.

Pure: no model and no I/O. The runner loads each judge model and asks it one
claim at a time with these messages; M9 scores the verdicts. The prompt is
hashed, so a calibration made with one prompt is never applied to another.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from docsummarizer import model_manager, provenance
from eval import metrics

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

JUDGE_N_CTX = 8192  # a harness value, not the app's context policy
JUDGE_MAX_TOKENS = 8  # one word, with room for markdown around it
JUDGE_TEMPLATE_ALLOWANCE = 64  # chat-template tokens around the two turns

JUDGE_SYSTEM = "You check whether a claim is supported by evidence. Reply with exactly one word."
# Evidence comes before the claim, so claims sharing evidence reuse the cached prefix.
JUDGE_USER = (
    "Evidence:\n{evidence}\n\nClaim: {claim}\n\n"
    "Is every fact in the claim stated in or directly implied by the evidence? "
    "Answer SUPPORTED or UNSUPPORTED."
)

# The only answers a judge can give, as a llama.cpp grammar, so no verdict is lost to
# its spelling. The newline is no answer: some templates leave the one that opens the
# turn to the model, and refusing it would move the first word's odds.
JUDGE_GRAMMAR = r'root ::= "\n"? ("SUPPORTED" | "UNSUPPORTED")'

Verdict = Literal["SUPPORTED", "UNSUPPORTED"]
EvidenceSource = Literal["citation", "windows", "whole"]

NEIGHBOURS = 2  # sentences either side of a cited one
WINDOW_CHARS = 400
WINDOW_STRIDE = 200
WINDOWS = 3  # windows kept per claim
CJK_GRAM_SHARE = 0.3  # a claim this CJK is matched by 2-grams
CJK_GRAM = 2
LATIN_GRAM = 4

_FIRST_WORD = re.compile(r"[\W_]*(\w+)")
_SPACES = re.compile(r"\s+")


@dataclass(frozen=True)
class Claim:
    """One checkable statement of a summary and the source span it cites, if any."""

    index: int  # position among the case run's claims
    text: str
    citation: tuple[int, int] | None  # (start, end) in the document


@dataclass(frozen=True)
class Evidence:
    """The document text a claim is judged against, and how it was chosen."""

    text: str
    source: EvidenceSource


def judge_messages(evidence: str, claim: str) -> list[dict[str, str]]:
    """The two chat turns that ask a judge about one claim."""
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": JUDGE_USER.format(evidence=evidence, claim=claim)},
    ]


def judge_prompt_hash() -> str:
    """sha256 over the system and user texts: a calibration holds only for this value."""
    return hashlib.sha256(f"{JUDGE_SYSTEM}\0{JUDGE_USER}".encode()).hexdigest()


def _span(point: Mapping[str, object]) -> tuple[int, int] | None:
    citation = cast("Mapping[str, object] | None", point.get("citation"))
    if citation is None:
        return None
    return cast("int", citation["start"]), cast("int", citation["end"])


def claims_for(case_run: Mapping[str, object], splitter: Callable[[str], list[str]]) -> list[Claim]:
    """A case run's claims, in display order.

    A summary with points gives its lead's units, then its point texts, each with
    its citation: Detailed's ``points``, Structured's ``sections`` in the app's
    section order. A summary without points (prose) gives its scored units. A run
    with no result has no claims.

    Args:
        case_run: A results file's ``case_run`` line.
        splitter: M2's unit splitter.

    Returns:
        The claims, indexed in that order.
    """
    result = cast("Mapping[str, object] | None", case_run.get("result"))
    if result is None:
        return []
    points = cast("list[Mapping[str, object]]", result.get("points") or [])
    sections = cast("Mapping[str, list[Mapping[str, object]]] | None", result.get("sections"))
    if sections:
        points = [
            point
            for name in model_manager._STRUCTURED_SECTIONS
            for point in sections.get(name) or []
        ]
    pairs: list[tuple[str, tuple[int, int] | None]]
    if points:
        lead = cast("str | None", result.get("lead")) or ""
        pairs = [(unit, None) for unit in splitter(lead)]
        pairs += [(cast("str", point["text"]), _span(point)) for point in points]
    else:
        text = cast("str", result.get("text") or "")
        pairs = [(unit, None) for unit in splitter(text) if metrics.is_scored(unit)]
    return [Claim(index, text, span) for index, (text, span) in enumerate(pairs)]


def _cited(document: str, citation: tuple[int, int]) -> str | None:
    sentences = provenance.split_sentences(document)
    hit = next((i for i, (_, end) in enumerate(sentences) if end > citation[0]), None)
    if hit is None:
        return None
    first = max(0, hit - NEIGHBOURS)
    last = min(len(sentences), hit + NEIGHBOURS + 1) - 1
    return document[sentences[first][0] : sentences[last][1]]


def _grams(text: str, n: int) -> set[str]:
    folded = _SPACES.sub(" ", text).casefold()
    return {folded[i : i + n] for i in range(len(folded) - n + 1)}


def _windows(claim: str, document: str) -> str:
    n = CJK_GRAM if metrics.cjk_share(claim) >= CJK_GRAM_SHARE else LATIN_GRAM
    wanted = _grams(claim, n)
    starts = range(0, max(1, len(document) - WINDOW_CHARS + WINDOW_STRIDE), WINDOW_STRIDE)
    scored = [
        (len(wanted & _grams(document[start : start + WINDOW_CHARS], n)), start) for start in starts
    ]
    # Most shared grams first; a tie keeps document order.
    best = sorted(start for _, start in sorted(scored, key=lambda pair: -pair[0])[:WINDOWS])
    merged: list[tuple[int, int]] = []
    for start in best:
        end = min(len(document), start + WINDOW_CHARS)
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return "\n\n".join(document[start:end] for start, end in merged)


def needs_whole(claim: str, label: str, *, cross_language: bool) -> bool:
    """Whether a claim is judged against the whole document.

    Character n-grams cannot match across languages: so a cross-language case's
    claims, and any claim M2 classifies away from the document's label, read it all.
    """
    return cross_language or metrics.classify_unit(claim) != label


def evidence_for(
    claim: str, document: str, *, citation: tuple[int, int] | None, whole: bool
) -> Evidence:
    """The evidence a claim is judged against.

    A citation gives the cited sentence and two sentences either side. Without
    one, ``whole`` gives the whole document, otherwise the three 400-char windows
    (200-char stride) sharing the most character n-grams with the claim, joined in
    document order: 2-grams for a claim at least 30 % Han / kana / Hangul, else
    case-folded 4-grams. Matching is set intersection only.

    Args:
        claim: The claim's text.
        document: The source document.
        citation: The claim's cited (start, end) span, if any.
        whole: The claim's language differs from the document's.

    Returns:
        The evidence and its source.
    """
    if citation is not None and (cited := _cited(document, citation)) is not None:
        return Evidence(cited, "citation")
    if whole:
        return Evidence(document, "whole")
    return Evidence(_windows(claim, document), "windows")


def order_claims(pairs: Sequence[tuple[Claim, Evidence]]) -> list[tuple[Claim, Evidence]]:
    """Group claims sharing evidence together, keeping first-seen order otherwise."""
    groups: dict[str, list[tuple[Claim, Evidence]]] = {}
    for pair in pairs:
        groups.setdefault(pair[1].text, []).append(pair)
    return [pair for group in groups.values() for pair in group]


def parse_verdict(text: str) -> Verdict | None:
    """The answer's first word, markdown and punctuation stripped; ``None`` if neither verdict."""
    match = _FIRST_WORD.match(text)
    word = match.group(1).casefold() if match else ""
    if word == "unsupported":
        return "UNSUPPORTED"
    if word == "supported":
        return "SUPPORTED"
    return None
