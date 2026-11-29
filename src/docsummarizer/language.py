# SPDX-License-Identifier: MIT
"""Name the language a document is written in, offline.

``detect_language`` wraps py3langid's statistical identifier. It loads no model
and opens no socket: the identifier's data ships with the package and is read
once per process, on the first call.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from py3langid.langid import LanguageIdentifier

# Each window is this many chars; a text longer than three of them is sampled.
_WINDOW = 20_000
_MIN_LETTERS = 40
_MIN_PROBABILITY = 0.9

TRADITIONAL_CHINESE = "Traditional Chinese"

# The identifier's codes this app can name. A code outside the table yields
# None, so a language is added only after the detector is measured on it.
LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
    "ru": "Russian",
    "uk": "Ukrainian",
    "pt": "Portuguese",
    "it": "Italian",
    "nl": "Dutch",
    "pl": "Polish",
    "tr": "Turkish",
    "ar": "Arabic",
    "hi": "Hindi",
    "vi": "Vietnamese",
    "sv": "Swedish",
    "cs": "Czech",
    "id": "Indonesian",
    "fi": "Finnish",
    "da": "Danish",
    "ro": "Romanian",
}

# Disjoint: no character appears in both sets.
_TRADITIONAL_ONLY = frozenset(
    "們個這來時為說國會對學過還後從長動進現發經開問間關與點實種樣頭書東車門見話讓認寫聽覺記應體變處總結"
)
_SIMPLIFIED_ONLY = frozenset(
    "们个这来时为说国会对学过还后从长动进现发经开问间关与点实种样头书东车门见话让认写听觉记应体变处总结"
)


@functools.lru_cache(maxsize=1)
def _identifier() -> LanguageIdentifier:
    """py3langid's identifier with normalised probabilities, built on first use."""
    from py3langid.langid import MODEL_FILE, LanguageIdentifier

    return LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)


def detect_language(text: str) -> str | None:
    """The name of ``text``'s language, or None when the identifier is unsure.

    None means: fewer than 40 letters, a probability below 0.9, or a language
    outside ``LANGUAGE_NAMES``.
    """
    # Start, middle and end windows: a long English preface or credits block
    # must not decide the language of the document behind it.
    if len(text) > 3 * _WINDOW:
        mid = len(text) // 2 - _WINDOW // 2
        text = "\n".join((text[:_WINDOW], text[mid : mid + _WINDOW], text[-_WINDOW:]))
    if sum(c.isalpha() for c in text) < _MIN_LETTERS:
        return None
    code, probability = _identifier().classify(text)
    if probability < _MIN_PROBABILITY:
        return None
    if code == "zh":
        # The name "Chinese" makes the model answer a Traditional document in
        # Simplified script, so the script is named explicitly.
        traditional = sum(c in _TRADITIONAL_ONLY for c in text)
        simplified = sum(c in _SIMPLIFIED_ONLY for c in text)
        return TRADITIONAL_CHINESE if traditional > simplified else "Chinese"
    return LANGUAGE_NAMES.get(code)
