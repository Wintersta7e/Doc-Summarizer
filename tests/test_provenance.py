# SPDX-License-Identifier: MIT
"""Tests for `docsummarizer.provenance` — sentence splitting + quote location.

Pure functions, no model: given a source string and a (model-emitted) quote,
locate the source sentence it came from, by char offsets into the full text.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import FrozenInstanceError
from difflib import SequenceMatcher
from pathlib import Path

import pytest

from docsummarizer import provenance
from docsummarizer.provenance import (
    MAX_SPAN_CHARS,
    SourceSpan,
    _normalize,
    is_verified_match,
    locate_quote,
    split_sentences,
)

_LOG = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# split_sentences — offsets must be exact slices of the source
# --------------------------------------------------------------------------- #
def _reject_every_match(_quote: str, _span_text: str) -> bool:
    return False


def test_split_sentences_returns_exact_offset_slices() -> None:
    text = "Foo bar. Baz qux! Quux?"
    spans = split_sentences(text)
    assert [text[s:e] for s, e in spans] == ["Foo bar.", "Baz qux!", "Quux?"]


def test_split_sentences_empty_text_is_empty() -> None:
    assert split_sentences("") == []
    assert split_sentences("   \n\n  ") == []


def test_split_sentences_no_terminal_punctuation_is_one_span() -> None:
    text = "a heading with no full stop"
    spans = split_sentences(text)
    assert len(spans) == 1
    assert text[spans[0][0] : spans[0][1]] == text


def test_split_sentences_offsets_are_into_full_text() -> None:
    text = "First sentence here. Second one follows."
    spans = split_sentences(text)
    # The second span must start partway through the document, not at 0.
    assert spans[1][0] > 0
    assert text[spans[1][0] : spans[1][1]] == "Second one follows."


def test_split_sentences_splits_on_newlines_after_punctuation() -> None:
    text = "Line one ends.\nLine two ends."
    spans = split_sentences(text)
    assert [text[s:e] for s, e in spans] == ["Line one ends.", "Line two ends."]


# --------------------------------------------------------------------------- #
# locate_quote — fuzzy-match a quote to the best source sentence
# --------------------------------------------------------------------------- #
_SOURCE = (
    "The harbour ferry is a flat-bottomed boat that crosses without a keel. "
    "It hauls itself along a steel cable stretched across the narrow channel. "
    "Records show the crossing is cheaper to run than the old bridge toll."
)

_WATER = (
    "The pumping station draws raw water from the reservoir through two intake pipes. "
    "Sand filters remove most of the sediment before the water reaches the treatment hall. "
    "Operators test the chlorine level every four hours and record it in the daily log."
)


def test_locate_quote_verbatim_match_returns_that_sentence() -> None:
    quote = "It hauls itself along a steel cable stretched across the narrow channel."
    span = locate_quote(quote, _SOURCE)
    assert span is not None
    assert _SOURCE[span.start : span.end] == quote
    assert span.score >= 0.99


def test_locate_quote_offsets_map_into_full_source() -> None:
    quote = "The harbour ferry is a flat-bottomed boat that crosses without a keel."
    span = locate_quote(quote, _SOURCE)
    assert span is not None
    assert span.start == 0
    assert _SOURCE[span.start : span.end] == quote


def test_locate_quote_unrelated_text_returns_none() -> None:
    assert locate_quote("The mitochondria is the powerhouse of the cell.", _SOURCE) is None


def test_locate_quote_empty_quote_returns_none() -> None:
    assert locate_quote("", _SOURCE) is None
    assert locate_quote("   ", _SOURCE) is None


def test_locate_quote_short_verbatim_fragment_grounds() -> None:
    # A 4-bit model often cites a phrase, not a whole sentence. A verbatim
    # fragment must still ground to its source sentence (coverage, not the
    # symmetric whole-sentence ratio).
    for fragment in ("without a keel", "steel cable", "cheaper to run"):
        span = locate_quote(fragment, _SOURCE)
        assert span is not None, fragment
        assert fragment in _SOURCE[span.start : span.end]


def test_locate_quote_threshold_governs_fuzzy_match() -> None:
    # A threshold can only raise the coverage bar: a strict one rejects a loose
    # paraphrase, and one below the default is refused rather than loosening it.
    quote = "the ferry needs neither sails nor an engine"
    assert locate_quote(quote, _SOURCE, threshold=0.99) is None
    with pytest.raises(ValueError, match="threshold"):
        _ = locate_quote(quote, _SOURCE, threshold=0.1)


def test_paraphrase_below_contiguous_bar_is_not_located() -> None:
    """A paraphrase with high summed coverage but no long contiguous run is not cited.

    Catches dropping the contiguous-run condition, so coverage summed over
    scattered blocks alone admits a paraphrase.
    """
    quote = "Operators check chlorine every four hours and note it in the log."
    start, end = split_sentences(_WATER)[2]
    sentence = _WATER[start:end]
    q = _normalize(quote)
    matcher = SequenceMatcher(None, q, _normalize(sentence), autojunk=False)
    sizes = [block.size for block in matcher.get_matching_blocks()]
    coverage = sum(sizes) / len(q)
    longest = max(sizes) / len(q)
    _LOG.info("coverage=%.3f longest=%.3f", coverage, longest)
    assert coverage >= 0.6
    assert longest < 0.5
    assert locate_quote(quote, _WATER) is None


def test_locate_quote_returns_best_verified_sentence() -> None:
    """The best-covering sentence that verifies wins, not the best-covering one.

    Catches ranking first and testing only the top-coverage sentence (rank,
    then filter), which returns ``None`` or the unverified sentence.
    """
    source = (
        "The quiet river once flooded half of the lower old town each spring. "
        "Every year the river flooded the lower fields."
    )
    quote = "the river flooded the lower town in spring"
    span = locate_quote(quote, source)
    assert span is not None
    assert span.quote == "Every year the river flooded the lower fields."
    assert source[span.start : span.end] == span.quote


def test_verified_predicate_cases() -> None:
    s1, s2, s3 = (_WATER[s:e] for s, e in split_sentences(_WATER))
    messy = (
        "Sand filters remove   most of the\n   sediment before the water\n"
        "reaches the treatment hall."
    )
    wrapped = f"{s1} {messy} {s3}"
    paraphrase = "Operators check chlorine every four hours and note it in the log."
    near = "Operators test the chlorine level every four hours and write it in the daily log."
    # (label, quote, text, threshold, expected span text or None, expected score or None)
    cases: list[tuple[str, str, str, float, str | None, float | None]] = [
        ("a verbatim sentence", s2, _WATER, 0.6, s2, 1.0),
        ("b wrapped source", s2, wrapped, 0.6, messy, 1.0),
        (
            "c wrapped quote",
            (
                "Sand filters  remove most of the\n"
                "sediment before  the water reaches the treatment hall."
            ),
            _WATER,
            0.6,
            s2,
            None,
        ),
        ("d paraphrase", paraphrase, _WATER, 0.6, None, None),
        ("e too short", "pipes", _WATER, 0.6, None, None),
        ("f near-verbatim at default", near, _WATER, 0.6, s3, 0.963),
        ("f near-verbatim at 0.99", near, _WATER, 0.99, None, None),
        ("h CJK wrap spaces", _CJK_QUOTE, _CJK_SOURCE, 0.6, _CJK_SOURCE, 1.0),
    ]
    for label, quote, text, threshold, want, want_score in cases:
        span = locate_quote(quote, text, threshold=threshold)
        got = None if span is None else span.quote
        _LOG.info("%s: expected=%r got=%r", label, want, got)
        assert got == want, label
        if span is not None:
            assert is_verified_match(quote, span.quote), label
            assert text[span.start : span.end] == span.quote, label
            if want_score is not None:
                assert span.score == pytest.approx(want_score, abs=5e-4), label
    assert is_verified_match("pipes", _WATER) is False
    _LOG.info("g threshold below default: expected=ValueError")
    with pytest.raises(ValueError, match="threshold"):
        _ = locate_quote(s2, _WATER, threshold=0.1)


_CJK_SOURCE = "山谷裡的小鎮每年春天\n都會舉行一場盛大的\n燈籠節慶祝豐收"
_CJK_QUOTE = "山谷裡的小鎮每年春天都會舉行一場盛大的燈籠節慶祝豐收"


def test_cjk_quote_without_wrap_spaces_is_located() -> None:
    """A CJK quote that drops the source's line-wrap spaces is still cited.

    Catches dropping the CJK whitespace rule from ``_normalize``, so wrap
    spaces split the contiguous run.
    """
    span = locate_quote(_CJK_QUOTE, _CJK_SOURCE)
    assert span is not None
    assert (span.start, span.end) == (0, len(_CJK_SOURCE))
    assert span.score == 1.0
    assert is_verified_match(_CJK_QUOTE, span.quote)


def test_normalize_drops_only_whitespace_touching_cjk() -> None:
    assert _normalize("A  b\n c") == "a b c"
    assert _normalize("中文 字\n句") == "中文字句"
    assert _normalize("see 第三章 now") == "see第三章now"
    assert _normalize("한국어 문장") == "한국어문장"
    # Fullwidth "ABC", an ideographic space, then ASCII "def".
    assert _normalize("\uff21\uff22\uff23\u3000def") == "\uff41\uff42\uff43def"
    assert _normalize("ひらがな と カタカナ") == "ひらがなとカタカナ"


def test_non_verbatim_quotes_are_never_located() -> None:
    """Sentences restating a same-subject document in fresh words are never cited.

    Catches admitting or ranking by summed matching blocks alone. Admitted at
    authoring: ``63653fd``'s ``locate_quote`` located 42 of 48.
    """
    fixtures = Path(__file__).parent / "fixtures"
    reference = (fixtures / "provenance_reference.txt").read_text(encoding="utf-8")
    guide = (fixtures / "provenance_guide.txt").read_text(encoding="utf-8")
    quotes = [guide[s:e] for s, e in split_sentences(guide)]
    collapsed_reference = " ".join(reference.lower().split())
    for quote in quotes:
        assert " ".join(quote.lower().split()) not in collapsed_reference, quote
    located: list[str] = []
    for quote in quotes:
        _LOG.info("tried: %s", quote)
        if locate_quote(quote, reference) is not None:
            located.append(quote)
    _LOG.info("tried %s, located %s", len(quotes), len(located))
    assert len(quotes) >= 40
    assert located == []


def test_locate_quote_consults_is_verified_match(monkeypatch: pytest.MonkeyPatch) -> None:
    """``locate_quote`` grounds only through the public predicate.

    Catches inlining the conditions in ``locate_quote``, so a patched
    predicate no longer governs production grounding.
    """
    monkeypatch.setattr(provenance, "is_verified_match", _reject_every_match)
    s1 = _WATER[: split_sentences(_WATER)[0][1]]
    assert locate_quote(s1, _WATER) is None


def test_locate_quote_rejects_trivially_short_quote() -> None:
    # A 1-2 char "quote" would match almost anything; reject it.
    assert locate_quote("the", _SOURCE) is None


def test_split_sentences_keeps_abbreviations_whole() -> None:
    text = "Dr. Smith left at noon. He went home."
    spans = split_sentences(text)
    assert [text[s:e] for s, e in spans] == ["Dr. Smith left at noon.", "He went home."]


def test_split_sentences_keeps_initials_whole() -> None:
    text = "The U.S. economy grew. Inflation fell."
    spans = split_sentences(text)
    assert [text[s:e] for s, e in spans] == ["The U.S. economy grew.", "Inflation fell."]


@pytest.mark.parametrize(
    ("text", "sentences"),
    [
        # The abbreviation's word starts the text, which ends on a letter.
        ("Dr. Smith left", ["Dr. Smith left"]),
        # Only a dot can be an abbreviation's: "?" and "!" always end a sentence.
        ("Is it plan B? Ask the Dr! Then go.", ["Is it plan B?", "Ask the Dr!", "Then go."]),
        # One capital is an initial; one small letter or an acronym ends a sentence.
        (
            "Pick option a. Then go. I work at NASA. It is fun.",
            ["Pick option a.", "Then go.", "I work at NASA.", "It is fun."],
        ),
    ],
    ids=["text-start", "not-a-dot", "not-an-initial"],
)
def test_split_sentences_keeps_whole_only_at_an_abbreviation_dot(
    text: str, sentences: list[str]
) -> None:
    assert [text[s:e] for s, e in split_sentences(text)] == sentences


def test_locate_quote_grounds_sentence_with_abbreviation() -> None:
    source = "Dr. Smith reported a forty percent gain. The study ended early."
    quote = "Dr. Smith reported a forty percent gain."
    span = locate_quote(quote, source)
    assert span is not None
    assert source[span.start : span.end] == quote


# Invented dialogue; curly quotes are escaped so they cannot read as ASCII ones.
_DIALOGUE = (
    "“The kettle is boiling,” said Mara. “Take it off the stove.” Ivo shrugged.\n\n"
    "“Why me?” he asked. “You are closer to it.”\n\n"
    "“Because I said so!” She laughed."
)


@pytest.mark.parametrize(
    ("text", "sentences"),
    [
        (
            _DIALOGUE,
            [
                "“The kettle is boiling,” said Mara.",
                "“Take it off the stove.”",
                "Ivo shrugged.",
                "“Why me?”",
                "he asked.",
                "“You are closer to it.”",
                "“Because I said so!”",
                "She laughed.",
            ],
        ),
        # Paragraphs of nothing but quoted speech: every sentence ends on a closer.
        (
            "“We leave at dawn.”\n\n“Who decided that?”\n\n“I did.”",
            ["“We leave at dawn.”", "“Who decided that?”", "“I did.”"],
        ),
        (
            "He said “no.” Then he left.",
            ["He said “no.”", "Then he left."],
        ),
        ('She asked "now?" Nobody moved.', ['She asked "now?"', "Nobody moved."]),
        (
            "It rained (as forecast.) The match went on.",
            ["It rained (as forecast.)", "The match went on."],
        ),
        # Nested closers stay together with the sentence they close.
        ("He wrote (“done.”) We cheered.", ["He wrote (“done.”)", "We cheered."]),
        # Abbreviations and initials inside a quote still do not split it.
        (
            "“Ask Dr. Smith about U.S. policy.” She nodded.",
            ["“Ask Dr. Smith about U.S. policy.”", "She nodded."],
        ),
    ],
    ids=["dialogue", "quotes-only", "curly", "straight", "bracket", "nested", "abbreviation"],
)
def test_split_sentences_ends_a_sentence_after_its_closing_quote(
    text: str, sentences: list[str]
) -> None:
    """A full stop followed by closing quotes or brackets and whitespace ends a sentence.

    Mutation caught: ending an ASCII sentence only at whitespace right after
    ``.!?``, which makes quoted dialogue one sentence up to the span cap.
    """
    assert [text[s:e] for s, e in split_sentences(text)] == sentences


def test_locate_quote_from_dialogue_is_its_own_sentence() -> None:
    span = locate_quote("Take it off the stove.", _DIALOGUE)
    assert span is not None
    assert span.quote == "“Take it off the stove.”"
    assert _DIALOGUE[span.start : span.end] == span.quote


def test_max_span_chars_is_the_span_cap() -> None:
    assert MAX_SPAN_CHARS == 1000


def test_source_span_is_frozen() -> None:
    span = SourceSpan(start=0, end=5, quote="hello", score=1.0)
    for field in dataclasses.fields(span):
        with pytest.raises(FrozenInstanceError):
            setattr(span, field.name, 3)


# --------------------------------------------------------------------------- #
# Sentence boundaries without whitespace, and the span cap
# --------------------------------------------------------------------------- #
# Fullwidth punctuation and the Urdu full stop are escaped: they read as their ASCII twins.
_BOUNDARY_CASES: list[tuple[str, list[str]]] = [
    # Full stops without a following space.
    (
        "今天下雨。我们在家\uff01你去吗\uff1f好",
        ["今天下雨。", "我们在家\uff01", "你去吗\uff1f", "好"],
    ),
    ("見た｡次だ", ["見た｡", "次だ"]),
    # Closing brackets and quotes after a terminator stay with its sentence.
    ("他说\uff1a「走吧\uff01」然后离开了。", ["他说\uff1a「走吧\uff01」", "然后离开了。"]),
    ("\uff08完。\uff09下一章”开始。”结束", ["\uff08完。\uff09", "下一章”开始。”", "结束"]),
    # A run of terminators stays together.
    ("真的吗\uff1f\uff01是的。。。好吧", ["真的吗\uff1f\uff01", "是的。。。", "好吧"]),
    ("什么?\uff01对", ["什么?\uff01", "对"]),
    # Arabic, Urdu and Devanagari stops, with and without a space after them.
    ("هل أنت هنا؟نعم", ["هل أنت هنا؟", "نعم"]),
    ("یہ کتاب ہے\u06d4 وہ قلم ہے\u06d4", ["یہ کتاب ہے\u06d4", "وہ قلم ہے\u06d4"]),
    ("यह किताब है।वह कलम है॥", ["यह किताब है।", "वह कलम है॥"]),
    # Mixed scripts: each rule where it applies.
    ("第一句。Second one. 第三句\uff01", ["第一句。", "Second one.", "第三句\uff01"]),
    # ASCII splits at whitespace: abbreviations, initials and decimals stay whole,
    # and a full stop ends a sentence only at whitespace, after any closers.
    (
        "Dr. Reed paid 3.5 dollars. A. B. Lane agreed! Was it fair, vs. last year? Yes.",
        ["Dr. Reed paid 3.5 dollars.", "A. B. Lane agreed!", "Was it fair, vs. last year?", "Yes."],
    ),
    ('He said "stop." Then he left.', ['He said "stop."', "Then he left."]),
    ("Version 2.0 shipped.It works", ["Version 2.0 shipped.It works"]),
]


def _wrapped(sentences: list[str], width: int) -> tuple[str, list[tuple[int, int]]]:
    """``sentences`` joined with a newline after every ``width`` characters, and their spans."""
    raw: list[str] = []
    spans: list[tuple[int, int]] = []
    count = 0
    for sentence in sentences:
        start = len(raw)
        for char in sentence:
            raw.append(char)
            count += 1
            if count % width == 0:
                raw.append("\n")
        end = len(raw)
        while raw[end - 1].isspace():
            end -= 1
        spans.append((start, end))
    return "".join(raw), spans


def test_cjk_terminators_split_without_whitespace() -> None:
    """CJK and other unspaced full stops end sentences; ASCII text splits at whitespace.

    Mutation caught: ending sentences only at whitespace after ``.!?``, which
    makes a whole CJK document one sentence.
    """
    for text, expected in _BOUNDARY_CASES:
        assert [text[s:e] for s, e in split_sentences(text)] == expected, text

    sentences = [
        f"第{i}号记录\uff1a河边的磨坊今天磨了{i}袋大麦\uff0c工人们在傍晚前清点了仓库里的存货。"
        for i in range(170)
    ]
    text, spans = _wrapped(sentences, 23)
    assert len(text) > 6000
    target = 57
    span = locate_quote(sentences[target], text)
    assert span is not None
    assert (span.start, span.end) == spans[target]
    assert "\n" in span.quote  # the source wraps inside the sentence the quote copied whole


_MAX_CASE_WORDS = 625  # 8 characters a word with its space: a 4,999-character text


def _clean_words(first: int, last: int, skip: tuple[int, ...] = ()) -> str:
    return " ".join(f"row{i:04d}" for i in range(first, last) if i not in skip)


def _longest_block(quote: str, text: str) -> tuple[int, int]:
    """The longest block's first ``MAX_SPAN_CHARS`` characters in ``text``, trimmed."""
    blocks = SequenceMatcher(None, quote, text, autojunk=False).get_matching_blocks()
    longest = max(blocks, key=lambda block: block.size)
    start, end = longest.b, longest.b + min(longest.size, MAX_SPAN_CHARS)
    while text[start].isspace():
        start += 1
    while text[end - 1].isspace():
        end -= 1
    return start, end


def test_span_never_exceeds_cap() -> None:
    """A sentence over the cap narrows to a verified window aligned on the quote.

    Mutation caught: returning the whole sentence however long, which cites
    thousands of characters for one quote.
    """
    # Lowercase, single-spaced ASCII: normalized text equals the raw text.
    clean = _clean_words(0, _MAX_CASE_WORDS)
    cases: list[tuple[str, str, str, str | None]] = [
        # (label, text, quote, the exact span a verbatim quote must give)
        ("verbatim", clean, _clean_words(100, 112), _clean_words(100, 112)),
        ("two words short", clean, _clean_words(300, 340, (305, 310)), None),
        ("over the cap", clean, _clean_words(400, 550), None),
        ("far over the cap", clean, _clean_words(0, 300), None),
        ("unrelated", clean, "the harbour ferry crosses without a keel", None),
    ]
    irregular = "".join(
        f"Row{i:04d}" + ("\n   " if i % 7 == 6 else " ") for i in range(_MAX_CASE_WORDS)
    )
    verbatim = irregular[irregular.index("Row0200") : irregular.index("Row0216") - 1].strip()
    cases.append(("verbatim, irregular spacing", irregular, verbatim, verbatim))
    # Fullwidth digits: a wrap between two ASCII digits would normalize to a space.
    fullwidth = str.maketrans("0123456789", "".join(chr(0xFF10 + d) for d in range(10)))
    pieces = [f"第{i}号磨坊磨了{i}袋大麦\uff0c".translate(fullwidth) for i in range(500)]
    cjk, spans = _wrapped(pieces, 31)
    wanted = cjk[spans[200][0] : spans[203][1]]
    cases.append(("verbatim CJK, wraps removed", cjk, "".join(pieces[200:204]), wanted))

    located: list[str] = []
    for label, text, quote, exact in cases:
        assert len(text) >= 4999, label
        assert len(split_sentences(text)) == 1, label  # one sentence: the cap must narrow it
        span = locate_quote(quote, text)
        located.append(f"{label}: {None if span is None else (span.start, span.end)}")
        if span is None:
            assert label in {"far over the cap", "unrelated"}, label
            continue
        assert span.quote == text[span.start : span.end], label
        assert span.end - span.start <= MAX_SPAN_CHARS, label
        assert is_verified_match(quote, span.quote), label
        if exact is not None:
            assert span.quote == exact, label
        if text is clean:
            block_start, block_end = _longest_block(quote, text)
            assert span.start <= block_start, label
            assert block_end <= span.end, label
    _LOG.info("span cap cases: %s", located)
    assert len(located) == len(cases)
