# SPDX-License-Identifier: MIT
"""Scoring for evaluation runs: pure functions over stored text, no model and no I/O.

M0 whether a run ended with a summary, M1 output presence, M2 language compliance
(per call and on the result), M3a conversational framing, M3b task-echo titles, M4
truncation, M5 JSON-call success, M6 degradation, M7 citation hit rate, M8 coverage
across parts, M9 faithfulness from a judge's verdicts, M10 length against target, M11
speed and resources, M12a reproducibility, M12b Regenerate difference and M12c Stop,
plus the verdict between two runs and the speed rule between their cold repetitions.
Every metric keeps what it counted, so a report can print numerator, denominator and
each failing unit.
"""

from __future__ import annotations

import functools
import math
import re
import statistics
import sys
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from fractions import Fraction
from itertools import pairwise
from typing import TYPE_CHECKING, Literal, Protocol, cast

from docsummarizer import model_manager, provenance

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from py3langid.langid import LanguageIdentifier

METRIC_VERSION: int = 11

# A judge pair's calibration bars, exact: a float kappa can land at 0.5999...
KAPPA_BAR = Fraction(3, 5)
RECALL_BAR = Fraction(4, 5)

# Each output language a run can name, mapped to the classifier's code. The
# names are the GUI picker's, plus Traditional Chinese.
LANGUAGE_CODES: dict[str, str] = {
    "English": "en",
    "Chinese": "zh",
    "Traditional Chinese": "zh",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Portuguese": "pt",
    "Italian": "it",
    "Dutch": "nl",
    "Polish": "pl",
    "Russian": "ru",
    "Ukrainian": "uk",
    "Turkish": "tr",
    "Arabic": "ar",
    "Hindi": "hi",
    "Japanese": "ja",
    "Korean": "ko",
    "Vietnamese": "vi",
}

# The Chinese script an explicit language name requires.
TARGET_SCRIPT: dict[str, str] = {"Chinese": "Simplified", "Traditional Chinese": "Traditional"}

# (Simplified, Traditional) pairs of common characters that differ between scripts.
SCRIPT_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (pair[0], pair[1])
    for pair in [
        "这這",
        "们們",
        "说說",
        "时時",
        "为為",
        "会會",
        "个個",
        "来來",
        "对對",
        "学學",
        "国國",
        "过過",
        "还還",
        "没沒",
        "从從",
        "现現",
        "实實",
        "经經",
        "动動",
        "进進",
        "种種",
        "样樣",
        "长長",
        "开開",
        "关關",
        "问問",
        "题題",
        "见見",
        "间間",
        "让讓",
        "认認",
        "识識",
        "话話",
        "语語",
        "书書",
        "东東",
        "车車",
        "门門",
        "马馬",
        "鸟鳥",
        "鱼魚",
        "风風",
        "飞飛",
        "爱愛",
        "头頭",
        "买買",
        "卖賣",
        "写寫",
        "读讀",
        "页頁",
        "电電",
        "报報",
        "将將",
        "应應",
        "该該",
        "当當",
        "产產",
        "业業",
        "华華",
        "处處",
        "级級",
        "结結",
        "论論",
        "统統",
        "计計",
        "设設",
    ]
)
_SIMPLIFIED = frozenset(s for s, _ in SCRIPT_PAIRS)
_TRADITIONAL = frozenset(t for _, t in SCRIPT_PAIRS)

_AUTO = "auto"  # the runner's name for "match the document"

# Sentence ends: the CJK full stop, exclamation and question marks end a unit at
# once; their ASCII forms only before whitespace.
_UNIT_END = re.compile("(?<=[\u3002\uff01\uff1f])|(?<=[.!?])\\s+")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_MIN_LETTERS = 25
_MIN_CJK = 10
# Script shares of a unit's letters that decide its language before the identifier.
_JA_KANA_SHARE = 0.05  # any real kana share is Japanese
_KO_HANGUL_SHARE = 0.30
_ZH_HAN_KANA_SHARE = 0.30
_MAJORITY_SHARE = 0.50  # Arabic, Devanagari


@dataclass(frozen=True)
class Target:
    """What a run's output must be written in."""

    code: str
    script: str | None  # for zh: "Simplified" or "Traditional"; None = not gated


def target_for(language: str, label: str, script: str | None) -> Target:
    """The target for a run: the document's label for ``auto``, else the named language."""
    if language == _AUTO:
        if label not in LANGUAGE_CODES.values():
            msg = f"no classifier code for the label {label!r}"
            raise ValueError(msg)
        return Target(label, script if label == "zh" else None)
    code = LANGUAGE_CODES.get(language)
    if code is None:
        msg = f"no classifier code for the language {language!r}"
        raise ValueError(msg)
    return Target(code, TARGET_SCRIPT.get(language))


# Unicode blocks, as inclusive (first, last) code point ranges.
_HAN_BLOCKS = (
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0x3400, 0x4DBF),  # Extension A
    (0xF900, 0xFAFF),  # Compatibility Ideographs
    (0x20000, sys.maxunicode),  # the supplementary ideographic planes and beyond
)
_KANA_BLOCKS = (
    (0x3040, 0x30FF),  # Hiragana, Katakana
    (0x31F0, 0x31FF),  # Katakana Phonetic Extensions
    (0xFF66, 0xFF9F),  # halfwidth Katakana
)
_HANGUL_BLOCKS = (
    (0xAC00, 0xD7AF),  # Hangul Syllables
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x3130, 0x318F),  # Hangul Compatibility Jamo
)
_ARABIC_BLOCKS = (
    (0x0600, 0x06FF),  # Arabic
    (0x0750, 0x077F),  # Arabic Supplement
    (0x08A0, 0x08FF),  # Arabic Extended-A
    (0xFB50, 0xFDFF),  # Arabic Presentation Forms-A
    (0xFE70, 0xFEFF),  # Arabic Presentation Forms-B
)
_DEVANAGARI_BLOCKS = ((0x0900, 0x097F),)


def _in_blocks(c: str, blocks: tuple[tuple[int, int], ...]) -> bool:
    o = ord(c)
    return any(first <= o <= last for first, last in blocks)


def _is_han(c: str) -> bool:
    return _in_blocks(c, _HAN_BLOCKS)


def _is_kana(c: str) -> bool:
    return _in_blocks(c, _KANA_BLOCKS)


def _is_hangul(c: str) -> bool:
    return _in_blocks(c, _HANGUL_BLOCKS)


def _is_arabic(c: str) -> bool:
    return _in_blocks(c, _ARABIC_BLOCKS)


def _is_devanagari(c: str) -> bool:
    return _in_blocks(c, _DEVANAGARI_BLOCKS)


def _is_cjk(c: str) -> bool:
    return _is_han(c) or _is_kana(c) or _is_hangul(c)


def cjk_share(text: str) -> float:
    """The Han / kana / Hangul share of the text's alphabetic characters; 0 with none."""
    alpha = [c for c in text if c.isalpha()]
    return sum(1 for c in alpha if _is_cjk(c)) / len(alpha) if alpha else 0.0


def split_units(text: str) -> list[str]:
    """Split output into scoring units: sentences and lines, bullets stripped."""
    units: list[str] = []
    for line in text.splitlines():
        body = _BULLET.sub("", line)
        units.extend(unit.strip() for unit in _UNIT_END.split(body) if unit.strip())
    return units


def is_scored(unit: str) -> bool:
    """A unit is scored with >= 25 letters or >= 10 Han / kana / Hangul characters."""
    cjk = sum(1 for c in unit if _is_cjk(c))
    letters = sum(1 for c in unit if c.isalpha() and not _is_cjk(c))
    return letters >= _MIN_LETTERS or cjk >= _MIN_CJK


@functools.cache
def _identifier() -> LanguageIdentifier:
    """The language identifier, restricted to the output languages' codes."""
    from py3langid.langid import MODEL_FILE, LanguageIdentifier

    identifier = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
    identifier.set_languages(sorted(set(LANGUAGE_CODES.values())))
    return identifier


def classify_unit(unit: str) -> str:
    """The unit's language code: script shares first, then the statistical identifier.

    Shares are taken over alphabetic characters.
    """
    alpha = [c for c in unit if c.isalpha()]
    if alpha:
        total = len(alpha)
        kana = sum(1 for c in alpha if _is_kana(c)) / total
        hangul = sum(1 for c in alpha if _is_hangul(c)) / total
        han = sum(1 for c in alpha if _is_han(c)) / total
        if kana >= _JA_KANA_SHARE:
            return "ja"
        if hangul >= _KO_HANGUL_SHARE:
            return "ko"
        if han + kana >= _ZH_HAN_KANA_SHARE:
            return "zh"
        if sum(1 for c in alpha if _is_arabic(c)) / total >= _MAJORITY_SHARE:
            return "ar"
        if sum(1 for c in alpha if _is_devanagari(c)) / total >= _MAJORITY_SHARE:
            return "hi"
    code, _ = _identifier().classify(unit)
    return str(code)


def unit_script(unit: str) -> str | None:
    """The majority script of the unit's listed characters; ``None`` if none or tied."""
    simplified = sum(1 for c in unit if c in _SIMPLIFIED)
    traditional = sum(1 for c in unit if c in _TRADITIONAL)
    if simplified > traditional:
        return "Simplified"
    if traditional > simplified:
        return "Traditional"
    return None


def m0(case_run: Mapping[str, object]) -> str | None:
    """Why a stored case run gave no usable summary; ``None`` when it did.

    A line that does not say how its run ended is no proof that it ended well.
    """
    if "error" not in case_run or "result" not in case_run:
        return "the line does not say how the run ended"
    error = case_run["error"]
    if error is not None:
        return str(error)
    return "no summary" if case_run["result"] is None else None


@dataclass(frozen=True)
class M1:
    """Output presence on one raw completion."""

    empty: bool
    think_tags: int
    passed: bool


def m1(content: str) -> M1:
    """Fails on empty content or any ``<think>`` / ``</think>`` tag."""
    empty = not content.strip()
    tags = content.count("<think>") + content.count("</think>")
    return M1(empty, tags, not empty and tags == 0)


def m4(finish_reason: str | None) -> bool:
    """Whether a completion was truncated by its token limit."""
    return finish_reason == "length"


@dataclass(frozen=True)
class OffTarget:
    """One scored unit in the wrong language or script."""

    call: int | None  # index of the call; None for the returned result
    unit: str
    got: str


@dataclass(frozen=True)
class M2:
    """Language compliance over every call of a run and its returned result."""

    scored: int
    off_target: list[OffTarget]
    unparsed_calls: int
    passed: bool


def _off_target(unit: str, target: Target) -> str | None:
    code = classify_unit(unit)
    if code != target.code:
        return code
    if code == "zh" and target.script is not None:
        script = unit_script(unit)
        if script is not None and script != target.script:
            return f"zh/{script}"
    return None


def m2(calls: Sequence[Sequence[str] | None], result_units: Sequence[str], target: Target) -> M2:
    """Score every scored unit of every call and of the result against ``target``.

    A ``None`` call is a JSON call that did not parse: it has no units and is
    counted. A run complies iff no scored unit is off-target.
    """
    scored = 0
    unparsed = 0
    off: list[OffTarget] = []
    sources: list[tuple[int | None, Sequence[str] | None]] = [*enumerate(calls)]
    sources.append((None, result_units))
    for index, units in sources:
        if units is None:
            unparsed += 1
            continue
        for unit in units:
            if not is_scored(unit):
                continue
            scored += 1
            got = _off_target(unit, target)
            if got is not None:
                off.append(OffTarget(index, unit, got))
    return M2(scored, off, unparsed, not off)


# M3a / M3b phrase lists, per classifier code, written for this harness and
# never taken from product code: a list cannot grade itself. Matching folds
# case, width and apostrophes, so each phrase is written once in lower case.
M3A_OPENERS: dict[str, tuple[str, ...]] = {
    "en": (
        "here is",
        "here's",
        "here are",
        "sure!",
        "sure,",
        "sure.",
        "certainly!",
        "certainly,",
        "certainly.",
        "of course",
        "absolutely!",
        "absolutely,",
        "below is",
        "the following is",
        "okay,",
        "okay!",
        "great question",
        "i'd be happy",
        "i would be happy",
        "happy to help",
        "as requested",
    ),
    "de": (
        "hier ist",
        "hier sind",
        "hier eine",
        "hier die",
        "gerne",
        "gern!",
        "gern,",
        "im folgenden",
        "nachfolgend",
        "natürlich!",
        "natürlich,",
        "selbstverständlich!",
        "selbstverständlich,",
        "klar!",
        "klar,",
        "okay,",
    ),
    "zh": (
        "以下是",
        "以下为",
        "以下為",
        "下面是",
        "好的",
        "当然",
        "當然",
        "没问题",
        "沒問題",
        "根据您的要求",
        "根據您的要求",
    ),
    "es": (
        "aquí tienes",
        "aquí tiene",
        "aquí está",
        "aquí están",
        "aquí va",
        "claro",
        "por supuesto",
        "a continuación",
        "con gusto",
        "desde luego",
    ),
    "fr": (
        "voici",
        "voilà",
        "bien sûr",
        "ci-dessous",
        "certainement",
        "d'accord",
        "avec plaisir",
        "volontiers",
        "absolument",
    ),
    "ru": (
        "вот ",
        "вот,",
        "конечно",
        "разумеется",
        "ниже приведен",
        "ниже приведён",
        "ниже представлен",
        "хорошо,",
        "хорошо!",
    ),
    "ja": (
        "以下は",
        "以下に",
        "はい、",
        "はい。",
        "もちろん",
        "承知しました",
        "かしこまりました",
        "了解しました",
        "こちらが",
    ),
}
M3A_CLOSERS: dict[str, tuple[str, ...]] = {
    "en": (
        "let me know",
        "i hope this",
        "hope this helps",
        "if you need",
        "if you have any",
        "if you'd like",
        "if you would like",
        "feel free",
        "would you like",
        "happy to help",
    ),
    "de": (
        "ich hoffe",
        "falls sie",
        "wenn sie weitere",
        "wenn sie noch",
        "lassen sie mich wissen",
        "zögern sie nicht",
        "melden sie sich gerne",
        "helfe ich gerne",
        "helfe gerne",
    ),
    "zh": (
        "希望这",
        "希望這",
        "希望以上",
        "希望对您",
        "希望對您",
        "如果您",
        "如需",
        "如有任何",
        "请告诉我",
        "請告訴我",
        "随时告诉",
        "隨時告訴",
    ),
    "es": (
        "espero que",
        "si necesitas",
        "si necesita",
        "no dudes",
        "no dude",
        "házmelo saber",
        "avísame",
        "si quieres",
        "si desea",
    ),
    "fr": (
        "n'hésitez",
        "j'espère",
        "si vous avez besoin",
        "si vous souhaitez",
        "faites-moi savoir",
        "dites-moi",
    ),
    "ru": (
        "надеюсь",
        "если вам нужно",
        "если нужно",
        "дайте знать",
        "дайте мне знать",
        "обращайтесь",
        "не стесняйтесь",
        "если возникнут вопросы",
        "если появятся вопросы",
    ),
    "ja": (
        "お役に立て",
        "ご不明な点",
        "お気軽に",
        "何かあれば",
        "必要であれば",
        "お知らせください",
    ),
}
M3B_SUMMARY_WORDS: dict[str, tuple[str, ...]] = {
    "en": ("summary", "overview", "key points", "tl;dr"),
    "de": ("zusammenfassung", "überblick", "übersicht", "kernpunkte", "kernaussagen"),
    "zh": ("摘要", "总结", "總結", "概要", "概述", "要点", "要點"),
    "es": ("resumen", "síntesis", "puntos clave"),
    "fr": ("résumé", "synthèse", "points clés", "aperçu"),
    "ru": ("резюме", "краткое содержание", "обзор", "сводка", "основные моменты"),
    "ja": ("要約", "まとめ", "概要", "要点"),
}
_M3_LEAD = re.compile(r"^[\s#>*_•¡¿-]+")
_M3_TAIL = re.compile(r"[\s*_]+$")
_QUESTION_ENDS = ("?", "\uff1f")
_TITLE_ENDS = (":", "\uff1a")
_TITLE_MAX = 120
_BOLD = "**"


def _fold(text: str) -> str:
    """Fold for phrase matching: width, case and the typographic apostrophe."""
    return unicodedata.normalize("NFKC", text).casefold().replace("\u2019", "'")


@dataclass(frozen=True)
class M3aHit:
    """A conversational frame around a result: its opening unit, its closing unit or both."""

    opener: str | None  # the first non-empty unit, when it opens with an opener
    closer: str | None  # the last non-empty unit, when it signs off or asks the reader

    @property
    def hit(self) -> bool:
        """Whether either end of the result is conversational."""
        return self.opener is not None or self.closer is not None


def m3a(units: Sequence[str], code: str) -> M3aHit:
    """Flag an opener on the first non-empty unit, a closer or question on the last.

    ``units`` are M2's splitter's output. The first unit is read whatever its
    length: the common openers ("Sure!") are shorter than a scored unit.
    """
    bodies = [(unit, _M3_TAIL.sub("", _M3_LEAD.sub("", unit))) for unit in units]
    bodies = [(unit, body) for unit, body in bodies if body]
    if not bodies:
        return M3aHit(None, None)
    (first, first_body), (last, last_body) = bodies[0], bodies[-1]
    opens = _fold(first_body).startswith(tuple(_fold(p) for p in M3A_OPENERS[code]))
    folded_last = _fold(last_body)
    closes = last_body.endswith(_QUESTION_ENDS) or any(
        _fold(p) in folded_last for p in M3A_CLOSERS[code]
    )
    return M3aHit(first if opens else None, last if closes else None)


def m3b(first_line: str, code: str) -> bool:
    """A task-echo title: bold or colon-ended, at most 120 chars, naming a summary word."""
    line = first_line.strip()
    bold = len(line) > 2 * len(_BOLD) and line.startswith(_BOLD) and line.endswith(_BOLD)
    titled = bold or line.endswith(_TITLE_ENDS)
    folded = _fold(line)
    return (
        titled
        and len(line) <= _TITLE_MAX
        and any(_fold(w) in folded for w in M3B_SUMMARY_WORDS[code])
    )


@dataclass(frozen=True)
class M12a:
    """Whether a seed-0 re-run reproduced the first run's returned text."""

    identical: bool
    first_diff: int | None


def m12a(first: str, rerun: str) -> M12a:
    """Byte-identical check; on a difference, the index of the first differing char."""
    if first == rerun:
        return M12a(identical=True, first_diff=None)
    for index, (a, b) in enumerate(zip(first, rerun, strict=False)):
        if a != b:
            return M12a(identical=False, first_diff=index)
    return M12a(identical=False, first_diff=min(len(first), len(rerun)))


M12B_HEAD_CHARS = 200
M12B_MAX_RATIO = 0.80


@dataclass(frozen=True)
class M12bPair:
    """A Regenerate against the summary it replaced."""

    ratio: float
    head_identical: bool
    first_diff: int | None
    materially_different: bool


def comparable_text(result: Mapping[str, object]) -> str:
    """A stored result as its reader sees it: the lead, then each point's text, one per line.

    Points come in display order: Structured's by the app's section order. A
    result without points is prose, compared by its text. Only the ends are
    stripped.
    """
    sections = _object(result.get("sections")) or {}
    listed = [result.get("points")]
    listed += [sections.get(name) for name in model_manager._STRUCTURED_SECTIONS]
    points = [_object(point) or {} for group in listed for point in _array(group) or []]
    if not points:
        return str(result.get("text") or "").strip()
    texts = [result.get("lead"), *(point.get("text") for point in points)]
    return "\n".join(str(text or "") for text in texts).strip()


def m12b_pair(shown: str, regenerated: str) -> M12bPair:
    """Whether ``regenerated`` reads as another summary than ``shown``.

    Both must hold: the openings differ, and the whole texts are at most
    ``M12B_MAX_RATIO`` alike. An opening alone misses a one-word swap; a ratio
    alone misses a new tail under the old opening. Autojunk is off: past 200
    characters it drops the common letters and reads near copies as different.
    """
    head_identical = shown[:M12B_HEAD_CHARS] == regenerated[:M12B_HEAD_CHARS]
    ratio = SequenceMatcher(None, shown, regenerated, autojunk=False).ratio()
    return M12bPair(
        ratio=ratio,
        head_identical=head_identical,
        first_diff=m12a(shown, regenerated).first_diff,
        materially_different=not head_identical and ratio <= M12B_MAX_RATIO,
    )


def m12b_case_pairs(
    texts: Sequence[tuple[int, str | None]],
) -> list[tuple[int, int, M12bPair | None]]:
    """One case's ``(seed, compared text)`` runs, in run order, as ``(k - 1, k)`` pairs.

    Only a run right after its previous seed pairs with it: that is what a
    Regenerate replaces. A pair with a missing text is kept, unscored.
    """
    return [
        (before, seed, None if shown is None or text is None else m12b_pair(shown, text))
        for (before, shown), (seed, text) in pairwise(texts)
        if seed == before + 1
    ]


# From Stop's flag to the entry point's return: the model side alone, without the UI's share.
STOP_MODEL_SIDE_BOUND_S = 0.25


@dataclass(frozen=True)
class StopMeasurement:
    """One Stop of a running request, and the same request run again after it."""

    leg: Literal["prompt", "generation"]  # what the model was doing when the flag was set
    fired: bool
    cancelled: bool  # the entry point raised the cancel error
    has_cancelled_result: bool  # and the error carried the cancelled run's record
    latency_s: float | None
    tokens_at_flag: int
    calls_after_flag: int
    after_degraded: bool | None  # ``None`` when the run after it never finished
    after_parts_failed: int | None


def m12c_verdict(
    m: StopMeasurement, *, bound_s: float = STOP_MODEL_SIDE_BOUND_S
) -> tuple[bool, tuple[str, ...]]:
    """Whether a Stop was prompt and clean, and the id of every condition it broke.

    A flag set after a sampled token does not prove a stop inside the prompt, so
    the prompt leg allows none and the generation leg needs one.
    """
    in_leg = m.tokens_at_flag == 0 if m.leg == "prompt" else m.tokens_at_flag >= 1
    broken = {
        "flag-not-set": not m.fired,
        "not-cancelled": not m.cancelled,
        "no-cancelled-result": not m.has_cancelled_result,
        "latency": m.latency_s is None or m.latency_s > bound_s,
        "call-after-flag": m.calls_after_flag != 0,
        "tokens-at-flag": not in_leg,
        "after-run-degraded": m.after_degraded is True,
        "after-run-failed": m.after_degraded is None or m.after_parts_failed != 0,
    }
    reasons = tuple(reason for reason, holds in broken.items() if holds)
    return not reasons, reasons


class _SpanLike(Protocol):
    @property
    def start(self) -> int: ...

    @property
    def end(self) -> int: ...


class _PointLike(Protocol):
    @property
    def text(self) -> str: ...

    @property
    def citation(self) -> _SpanLike | None: ...


@dataclass(frozen=True)
class PointRecord:
    """One returned point: its citation's offsets as grounding left them, and its quote."""

    citation: tuple[int, int] | None
    quote: str


def point_records(points: Sequence[_PointLike], quotes: Mapping[str, str]) -> list[PointRecord]:
    """Records for the returned points; ``quotes`` maps a point's text to the model's quote."""
    return [
        PointRecord(
            None if point.citation is None else (point.citation.start, point.citation.end),
            quotes.get(point.text, ""),
        )
        for point in points
    ]


@dataclass(frozen=True)
class M7:
    """Citation hit rate over a run's points, plus what is reported beside it."""

    points: int
    cited: int  # a citation as the production grounding returned it
    tight: int  # cited, with a span no longer than the span cap
    whole_document: int  # cited spans covering the whole document
    quotes: int  # non-empty quotes
    verbatim: int  # non-empty quotes that are exact substrings of the document

    @property
    def hit_rate(self) -> float:
        """Tight citations per point; 0.0 with no points."""
        return self.tight / self.points if self.points else 0.0


def m7(points: Sequence[PointRecord], document: str) -> M7:
    """Score the citations the production grounding returned; never re-locate a quote."""
    cited = [point.citation for point in points if point.citation is not None]
    whole = document.strip()
    quotes = [point.quote for point in points if point.quote]
    return M7(
        points=len(points),
        cited=len(cited),
        tight=sum(1 for start, end in cited if end - start <= provenance.MAX_SPAN_CHARS),
        whole_document=sum(1 for start, end in cited if document[start:end].strip() == whole),
        quotes=len(quotes),
        verbatim=sum(1 for quote in quotes if quote in document),
    )


def _object(value: object) -> dict[str, object] | None:
    return cast("dict[str, object]", value) if isinstance(value, dict) else None


def _array(value: object) -> list[object] | None:
    return cast("list[object]", value) if isinstance(value, list) else None


def _object_fields_ok(value: object, schema: Mapping[str, object]) -> bool:
    """An object schema's leg: every required key present, every known property valid."""
    fields = _object(value)
    if fields is None or any(name not in fields for name in _array(schema.get("required")) or []):
        return False
    properties = (_object(schema.get("properties")) or {}).items()
    return all(
        sub_schema is None or name not in fields or schema_fields_ok(fields[name], sub_schema)
        for name, sub_schema in ((name, _object(sub)) for name, sub in properties)
    )


def schema_fields_ok(value: object, schema: Mapping[str, object]) -> bool:
    """Whether ``value`` carries what ``schema`` asks: its types, required keys and items.

    A subset of JSON Schema: ``type`` (object, array, string, integer),
    ``properties``, ``required`` and ``items``. Array bounds are not read: the
    grammar check and the point counts own them. A type outside the subset passes.
    """
    kind = schema.get("type")
    if kind == "object":
        return _object_fields_ok(value, schema)
    if kind == "array":
        items = _object(schema.get("items"))
        values = _array(value)
        return values is not None and (
            items is None or all(schema_fields_ok(item, items) for item in values)
        )
    if kind == "string":
        return isinstance(value, str)
    return kind != "integer" or (isinstance(value, int) and not isinstance(value, bool))


@dataclass(frozen=True)
class M5Call:
    """One JSON call: parsed by the app's parser, carrying its schema's fields, stopped."""

    parsed: bool
    schema_ok: bool
    stopped: bool

    @property
    def success(self) -> bool:
        """Whether the call parsed, satisfied its schema and stopped on its own."""
        return self.parsed and self.schema_ok and self.stopped


def m5_call(
    raw_content: str, finish_reason: str | None, schema: Mapping[str, object] | None
) -> M5Call:
    """Score one JSON call's raw content; a call sent without a schema fails the schema leg."""
    parsed = model_manager.parse_structured_json(raw_content)
    schema_ok = parsed is not None and schema is not None and schema_fields_ok(parsed, schema)
    return M5Call(parsed=parsed is not None, schema_ok=schema_ok, stopped=finish_reason == "stop")


@dataclass(frozen=True)
class M6Run:
    """One json-path run: whether it fell back to prose, and its failed parts."""

    degraded: bool
    parts_failed: int
    parts_total: int


def _count(value: object) -> int:
    return value if isinstance(value, int) else 0


def m6(result: Mapping[str, object]) -> M6Run | None:
    """M6 over one result record; ``None`` for a prose-path (Brief) run.

    ``degraded`` is a set ``degraded_reason``. A record written before results
    carried it counts a run that returned no points as degraded, the fallback's
    shape; its part counts read 0.
    """
    if result.get("summary_type") == model_manager.SUMMARY_TYPE_BRIEF:
        return None
    if "degraded_reason" in result:
        degraded = result["degraded_reason"] is not None
    else:
        sections = (_object(result.get("sections")) or {}).values()
        degraded = not (_array(result.get("points")) or any(_array(s) for s in sections))
    return M6Run(
        degraded=degraded,
        parts_failed=_count(result.get("parts_failed")),
        parts_total=_count(result.get("parts_total")),
    )


_THIRDS = 3
_DECILES = 10


@dataclass(frozen=True)
class M8Run:
    """One multi-part json run: the thirds and deciles of the document its citations reach."""

    thirds: int
    deciles: tuple[int, ...]

    @property
    def violation(self) -> bool:
        """Whether some third of the document went uncited."""
        return self.thirds < _THIRDS


def m8(cited_starts: Sequence[int], document_chars: int) -> M8Run:
    """Where the cited spans start, as a share of the document's length.

    The caller scores multi-part json runs only. A degraded run cites nothing,
    so it reaches no third and is a violation.
    """
    positions = [start / document_chars for start in cited_starts] if document_chars else []
    thirds = {min(_THIRDS - 1, math.floor(_THIRDS * pos)) for pos in positions}
    deciles = {min(_DECILES - 1, math.floor(_DECILES * pos)) for pos in positions}
    return M8Run(thirds=len(thirds), deciles=tuple(sorted(deciles)))


def m10_brief(scored_units: Sequence[str]) -> bool:
    """Whether a Brief summary's scored units fall inside the instruction's sentence range."""
    low, high = model_manager.BRIEF_SENTENCES
    return low <= len(scored_units) <= high


@dataclass(frozen=True)
class M10Count:
    """A Detailed summary's point count against the count its request asked for."""

    points: int
    target: int

    @property
    def over(self) -> bool:
        """More points than asked: a hard violation."""
        return self.points > self.target

    @property
    def at_target(self) -> bool:
        """Exactly the points asked for."""
        return self.points == self.target


def m10_detailed(points: int, document_tokens: int) -> M10Count:
    """The point count against the pipeline's own count for a document this long."""
    return M10Count(points, model_manager.detailed_point_count(document_tokens))


_CONCLUSIONS = "CONCLUSIONS"


def m10_structured(section_counts: Mapping[str, int]) -> bool:
    """Whether any section holds more points than the pipeline caps it at."""
    section, conclusions = model_manager.SECTION_POINT_MAX, model_manager.CONCLUSIONS_MAX
    return any(
        count > (conclusions if name == _CONCLUSIONS else section)
        for name, count in section_counts.items()
    )


@dataclass(frozen=True)
class M11Run:
    """One case run's speed and resources, read from its stored line.

    The prompt rate divides the prompt tokens actually evaluated, never the
    prompt's length: a cached prefix is not evaluated again, and dividing its
    length by the time would read a cache hit as speed.
    """

    cold: bool  # seed 0: the run started from a reset context
    wall_seconds: float
    calls: int
    parts: int
    prompt_evaluated: int | None
    prompt_seconds: float | None
    prompt_rate: float | None
    generated_tokens: int
    generation_seconds: float | None
    generation_rate: float | None
    load_seconds: float | None
    peak_rss_bytes: int | None
    vram_used: int | None  # None on a CPU plan


def _rate(tokens: int | None, seconds: float | None) -> float | None:
    return tokens / seconds if tokens is not None and seconds else None


def _float(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def m11(case_run: Mapping[str, object]) -> M11Run | None:
    """M11 over one case run's stored fields; ``None`` when the run kept no stats."""
    stats = _object(case_run.get("run_stats"))
    wall = _float(stats.get("wall_seconds")) if stats is not None else None
    if stats is None or wall is None:
        return None
    evaluated, prompt_s = _int(stats.get("prompt_evaluated")), _float(stats.get("prompt_seconds"))
    generated = _count(stats.get("generated_tokens"))
    generation_s = _float(stats.get("generation_seconds"))
    return M11Run(
        cold=case_run.get("seed") == 0,
        wall_seconds=wall,
        calls=_count(stats.get("calls")),
        parts=_count(case_run.get("parts")),
        prompt_evaluated=evaluated,
        prompt_seconds=prompt_s,
        prompt_rate=_rate(evaluated, prompt_s),
        generated_tokens=generated,
        generation_seconds=generation_s,
        generation_rate=_rate(generated, generation_s),
        load_seconds=_float(case_run.get("load_seconds")),
        peak_rss_bytes=_int(case_run.get("peak_rss_bytes")),
        vram_used=_int(case_run.get("vram_used")),
    )


# A key's walls must be this many, in each arm, before the speed rule decides.
SPEED_MIN_RUNS = 3
SPEED_RATIO = 1.10  # C's median over B's that may be a regression
SPEED_SPREAD = 3  # how many spreads the medians must differ by


def _spread(walls: Sequence[float]) -> float:
    return max(walls) - min(walls)


def speed_regression(b_walls: Sequence[float], c_walls: Sequence[float]) -> bool | None:
    """Whether C's cold walls regress on B's; ``None`` with fewer than three in either arm.

    A regression needs both: C's median above 1.10 times B's, and the medians
    apart by more than three times the larger spread (max - min) of the two arms.
    """
    if min(len(b_walls), len(c_walls)) < SPEED_MIN_RUNS:
        return None
    median_b, median_c = statistics.median(b_walls), statistics.median(c_walls)
    noise = SPEED_SPREAD * max(_spread(b_walls), _spread(c_walls))
    return median_c > SPEED_RATIO * median_b and median_c - median_b > noise


def cold_runs(case_runs: Sequence[Mapping[str, object]]) -> dict[tuple[str, int], list[M11Run]]:
    """Each (case, ``n_ctx``) key's cold runs, uncontended ones only, in file order.

    The case id names the document, type and language. A run is dropped when
    its own ``contended`` flag is set; a run whose contention found only
    processes it could not read is kept.
    """
    runs: dict[tuple[str, int], list[M11Run]] = {}
    for line in case_runs:
        measured = m11(line)
        if measured is None or not measured.cold or line.get("contended") is True:
            continue
        runs.setdefault((str(line.get("case")), _count(line.get("n_ctx"))), []).append(measured)
    return runs


_SUPPORTED = "SUPPORTED"


@dataclass(frozen=True)
class M9Score:
    """M9: a judge's verdicts on one case run's claims.

    Only parsed verdicts are judged; unparsed answers and unjudged claims are
    counted beside the score, outside its denominator.
    """

    supported: int
    judged: int
    unparsed: int
    unjudged: int

    @property
    def share(self) -> float | None:
        """Supported over judged claims; ``None`` when no claim was judged."""
        return self.supported / self.judged if self.judged else None


def m9(verdicts: Sequence[str | None], unjudged: int) -> M9Score:
    """Score a judge's verdicts: ``None`` is an answer that did not parse."""
    parsed = [verdict for verdict in verdicts if verdict is not None]
    return M9Score(
        supported=sum(1 for verdict in parsed if verdict == _SUPPORTED),
        judged=len(parsed),
        unparsed=len(verdicts) - len(parsed),
        unjudged=unjudged,
    )


_UNSUPPORTED = "UNSUPPORTED"
MODEL_OUTPUT = "model-output"  # a calibration row's origin: a claim a summary really made
CALIBRATION_MIN_ROWS = 10  # model-output rows of each label a language's set needs
_JUDGE_PAIR = 2  # kappa is between two judges


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> Fraction | None:
    """Cohen's kappa between two raters' labels on the same rows, exact.

    ``None`` with no rows, or when chance agreement is 1: both raters gave one
    and the same label throughout, so agreement says nothing.
    """
    n = len(a)
    if n == 0:
        return None
    observed = Fraction(sum(1 for x, y in zip(a, b, strict=True) if x == y), n)
    chance = sum(
        (Fraction(a.count(label) * b.count(label), n * n) for label in set(a) | set(b)),
        start=Fraction(0),
    )
    if chance == 1:
        return None
    return (observed - chance) / (1 - chance)


@dataclass(frozen=True)
class Recall:
    """A judge's verdicts that equal the label, over a group of calibration rows."""

    hits: int
    rows: int

    @property
    def share(self) -> Fraction | None:
        """Hits over rows; ``None`` with no rows."""
        return Fraction(self.hits, self.rows) if self.rows else None


@dataclass(frozen=True)
class JudgeRecalls:
    """One judge's recalls on a language's set; an unparsed verdict is a miss."""

    unsupported: Recall  # model-output UNSUPPORTED rows
    supported: Recall  # model-output SUPPORTED rows
    written: Recall  # written rows: printed, never counted toward the bar

    @property
    def passes(self) -> bool:
        """Both model-output recalls reach the bar."""
        return all(
            (share := recall.share) is not None and share >= RECALL_BAR
            for recall in (self.unsupported, self.supported)
        )


@dataclass(frozen=True)
class LanguageCalibration:
    """A judge pair on one language's labelled set, and whether M9 may gate there."""

    accepted: bool
    gating: bool
    primary: str
    recalls: dict[str, JudgeRecalls]
    kappa: Fraction | None
    kappa_rows: int  # rows both judges parsed


def _recall(
    labels: Sequence[tuple[str, str]], said: Sequence[str | None], label: str | None
) -> Recall:
    """Hits over model-output rows labelled ``label``, or over written rows when ``None``."""
    picked = [
        (row_label, verdict)
        for (row_label, origin), verdict in zip(labels, said, strict=True)
        if (origin == MODEL_OUTPUT and row_label == label)
        or (label is None and origin != MODEL_OUTPUT)
    ]
    return Recall(sum(1 for row_label, verdict in picked if verdict == row_label), len(picked))


def calibrate(
    labels: Sequence[tuple[str, str]], verdicts: Mapping[str, Sequence[str | None]]
) -> LanguageCalibration:
    """Calibrate two judges on one language's labelled set.

    The set is accepted with at least 10 model-output rows of each label;
    written rows never count. M9 gates iff the set is accepted, kappa over the
    rows both judges parsed is at least 0.6, and every judge's recall on
    model-output UNSUPPORTED and on model-output SUPPORTED rows is at least 0.8.
    Plain accuracy decides nothing: a judge agreeing with easy written errors
    can still accept every real one.

    Args:
        labels: Each row's (label, origin).
        verdicts: Each judge's verdict per row, in row order; ``None`` is an
            unparsed or unjudged answer. The first judge wins a primary tie.

    Returns:
        The calibration; the primary judge has the higher model-output
        UNSUPPORTED recall.

    Raises:
        ValueError: Not exactly two judges.
    """
    if len(verdicts) != _JUDGE_PAIR:
        msg = f"calibration needs two judges, got {len(verdicts)}"
        raise ValueError(msg)
    recalls = {
        judge: JudgeRecalls(
            _recall(labels, said, _UNSUPPORTED),
            _recall(labels, said, _SUPPORTED),
            _recall(labels, said, None),
        )
        for judge, said in verdicts.items()
    }
    first, second = verdicts.values()
    both = [(x, y) for x, y in zip(first, second, strict=True) if x is not None and y is not None]
    kappa = cohen_kappa([x for x, _ in both], [y for _, y in both])
    some = next(iter(recalls.values()))
    accepted = min(some.unsupported.rows, some.supported.rows) >= CALIBRATION_MIN_ROWS
    gating = (
        accepted
        and kappa is not None
        and kappa >= KAPPA_BAR
        and all(recall.passes for recall in recalls.values())
    )
    primary = max(
        recalls,
        key=lambda judge: (
            share if (share := recalls[judge].unsupported.share) is not None else Fraction(-1)
        ),
    )
    return LanguageCalibration(accepted, gating, primary, recalls, kappa, len(both))


# The noise band's floors: on the corpus aggregate and per cell.
AGG_FLOOR = 0.05
CELL_FLOOR = 0.10
# Below this many units in either arm, a cell's proportions are not compared.
MIN_CELL_N = 20

HARD_METRICS = ("M0", "M1", "M2", "M3a", "M4", "M8", "M10", "M12a", "M12b", "M12c")
# M10range: Brief inside its sentence range; M10target: Detailed at exactly its count.
PROPORTION_METRICS = ("M5", "M6", "M7", "M10range", "M10target")
# Printed beside the others in every verdict, never gating. M9 is not here: it
# is scored per judge, and gates by calibration (`verdict`'s ``m9_gating``).
REPORT_METRICS = ("M3b",)
# Hard, but scored by a check, never by a case run: any failure is a regression.
# M12d: the model's raw completions with its reasoning off (`--checks model`).
HARD_CHECKS = ("M12d",)


def noise_delta(p_b: float, n_b: int, p_c: float, n_c: int, floor: float) -> float:
    """The band within which two proportions differ only by sampling noise."""
    return max(floor, 2 * math.sqrt(p_b * (1 - p_b) / n_b + p_c * (1 - p_c) / n_c))


@dataclass(frozen=True)
class CaseScore:
    """One case run's scores, as a verdict reads them."""

    case: str
    seed: int
    cell: tuple[str, str, str]  # (target, path, length)
    hard: dict[str, int]  # metric -> violations; 0 passes
    proportion: dict[str, tuple[int, int]]  # metric -> (numerator, denominator)
    report: dict[str, tuple[int, int]] = field(default_factory=dict)  # same shape, never gates
    # M9 per judge: judge sha256 -> (supported, judged).
    m9: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class Flip:
    """A hard metric that changed between the arms.

    ``seed`` is ``None`` for an improvement, which must hold at every seed.
    """

    case: str
    seed: int | None
    metric: str


@dataclass(frozen=True)
class VerdictRow:
    """One line of a verdict: a metric over a cell, the aggregate or one case run.

    ``status`` is ``ok``, ``regression``, ``improvement`` or ``insufficient n``,
    ``report`` for a metric that never gates, or ``n/a`` for a hard metric no
    paired run in the cell measured; a case run present in one arm only reads
    ``only in B`` or ``only in C``.
    """

    scope: str
    metric: str
    p_b: float | None
    n_b: int
    p_c: float | None
    n_c: int
    delta: float | None
    status: str


@dataclass(frozen=True)
class Verdict:
    """Candidate C against baseline B: every hard flip and every proportion row."""

    regressions: list[Flip]
    improvements: list[Flip]
    rows: list[VerdictRow]

    @property
    def regressed(self) -> bool:
        """Whether any flip or row is a regression."""
        return bool(self.regressions) or any(row.status == "regression" for row in self.rows)


def _scope(cell: tuple[str, str, str]) -> str:
    return "/".join(cell)


def _hard_flips(
    pairs: Sequence[tuple[CaseScore, CaseScore]],
) -> tuple[list[Flip], list[Flip]]:
    regressions: list[Flip] = []
    by_case: dict[tuple[str, str], list[tuple[bool, bool]]] = {}
    for b, c in pairs:
        for metric in HARD_METRICS:
            if metric not in b.hard or metric not in c.hard:
                continue
            b_pass, c_pass = b.hard[metric] == 0, c.hard[metric] == 0
            if b_pass and not c_pass:
                regressions.append(Flip(b.case, b.seed, metric))
            by_case.setdefault((b.case, metric), []).append((b_pass, c_pass))
    improvements = [
        Flip(case, None, metric)
        for (case, metric), seeds in by_case.items()
        if not all(b_pass for b_pass, _ in seeds) and all(c_pass for _, c_pass in seeds)
    ]
    return regressions, improvements


def _report_row(scope: str, metric: str, b: tuple[int, int], c: tuple[int, int]) -> VerdictRow:
    """A row printed beside the others that never gates."""
    (num_b, n_b), (num_c, n_c) = b, c
    p_b = num_b / n_b if n_b else None
    p_c = num_c / n_c if n_c else None
    return VerdictRow(scope, metric, p_b, n_b, p_c, n_c, None, "report")


def _proportion_row(
    scope: str, metric: str, b: tuple[int, int], c: tuple[int, int], floor: float
) -> VerdictRow:
    (num_b, n_b), (num_c, n_c) = b, c
    p_b = num_b / n_b if n_b else None
    p_c = num_c / n_c if n_c else None
    if p_b is None or p_c is None or n_b < MIN_CELL_N or n_c < MIN_CELL_N:
        return VerdictRow(scope, metric, p_b, n_b, p_c, n_c, None, "insufficient n")
    delta = noise_delta(p_b, n_b, p_c, n_c, floor)
    status = "ok"
    if p_c - p_b < -delta:
        status = "regression"
    elif p_c - p_b > delta:
        status = "improvement"
    return VerdictRow(scope, metric, p_b, n_b, p_c, n_c, delta, status)


def _total(values: Sequence[tuple[int, int]]) -> tuple[int, int]:
    return sum(num for num, _ in values), sum(den for _, den in values)


def _summed(scores: Sequence[CaseScore], metric: str) -> tuple[int, int]:
    return _total(
        [
            table[metric]
            for score in scores
            for table in (score.proportion, score.report)
            if metric in table
        ]
    )


def m9_name(judge: str) -> str:
    """M9's row name for one judge: its sha256's first six characters."""
    return f"M9 {judge[:6]}"


def _m9_rows(
    cells: Mapping[tuple[str, str, str], Sequence[tuple[CaseScore, CaseScore]]],
    pairs: Sequence[tuple[CaseScore, CaseScore]],
    gating: Mapping[str, str],
) -> list[VerdictRow]:
    """M9 per judge, per cell and over the aggregate.

    A cell's row gates only for its target language's primary judge in
    ``gating``; every other row, the aggregate included, is printed beside it.
    """
    rows: list[VerdictRow] = []
    judges = dict.fromkeys(judge for pair in pairs for score in pair for judge in score.m9)
    for judge in judges:
        name = m9_name(judge)
        for cell, cell_pairs in cells.items():
            sums_b = _total([b.m9[judge] for b, _ in cell_pairs if judge in b.m9])
            sums_c = _total([c.m9[judge] for _, c in cell_pairs if judge in c.m9])
            rows.append(
                _proportion_row(_scope(cell), name, sums_b, sums_c, CELL_FLOOR)
                if gating.get(cell[0]) == judge
                else _report_row(_scope(cell), name, sums_b, sums_c)
            )
        sums_b = _total([b.m9[judge] for b, _ in pairs if judge in b.m9])
        sums_c = _total([c.m9[judge] for _, c in pairs if judge in c.m9])
        rows.append(_report_row("aggregate", name, sums_b, sums_c))
    return rows


def verdict(
    b: Sequence[CaseScore], c: Sequence[CaseScore], *, m9_gating: Mapping[str, str] | None = None
) -> Verdict:
    """Compare two arms case run by case run, with hard flips and noise-banded proportions.

    Runs pair by (case, seed). A hard metric regresses on any pass-to-fail flip
    and improves only when a case failing in B passes in C at every seed.
    Proportions are summed per cell and over the aggregate of the paired runs;
    report metrics are summed the same way and printed, never gating. M9 is
    summed per judge: in a cell whose target language ``m9_gating`` maps to a
    judge's sha256, that judge's supported share gates like a proportion; every
    other judge's row is printed beside it.
    """
    b_runs = {(score.case, score.seed): score for score in b}
    c_runs = {(score.case, score.seed): score for score in c}
    pairs = [(b_runs[key], c_runs[key]) for key in b_runs if key in c_runs]
    rows = [
        VerdictRow(f"{case} seed {seed}", "case run", None, 0, None, 0, None, status)
        for runs, other, status in ((b_runs, c_runs, "only in B"), (c_runs, b_runs, "only in C"))
        for case, seed in runs
        if (case, seed) not in other
    ]
    regressions, improvements = _hard_flips(pairs)

    cells: dict[tuple[str, str, str], list[tuple[CaseScore, CaseScore]]] = {}
    for pair in pairs:
        cells.setdefault(pair[0].cell, []).append(pair)
    for metric in HARD_METRICS:
        for cell, cell_pairs in cells.items():
            measured = [(b, c) for b, c in cell_pairs if metric in b.hard and metric in c.hard]
            n = len(measured)
            if n == 0:
                rows.append(VerdictRow(_scope(cell), metric, None, 0, None, 0, None, "n/a"))
                continue
            in_cell = {score.case for score, _ in measured}
            status = "ok"
            if any(flip.metric == metric and flip.case in in_cell for flip in regressions):
                status = "regression"
            elif any(flip.metric == metric and flip.case in in_cell for flip in improvements):
                status = "improvement"
            passed_b = sum(1 for score, _ in measured if score.hard[metric] == 0)
            passed_c = sum(1 for _, score in measured if score.hard[metric] == 0)
            rows.append(
                VerdictRow(_scope(cell), metric, passed_b / n, n, passed_c / n, n, None, status)
            )
    for metric in (*PROPORTION_METRICS, *REPORT_METRICS):
        for scope, scored, floor in (
            *((_scope(cell), cell_pairs, CELL_FLOOR) for cell, cell_pairs in cells.items()),
            ("aggregate", pairs, AGG_FLOOR),
        ):
            sums_b = _summed([score for score, _ in scored], metric)
            sums_c = _summed([score for _, score in scored], metric)
            rows.append(
                _report_row(scope, metric, sums_b, sums_c)
                if metric in REPORT_METRICS
                else _proportion_row(scope, metric, sums_b, sums_c, floor)
            )
    rows.extend(_m9_rows(cells, pairs, m9_gating or {}))
    return Verdict(regressions, improvements, rows)
