# SPDX-License-Identifier: MIT
"""Which language every model call of a request is told to write in.

Documents are written for this file.
"""

from docsummarizer.model_manager import (
    _SUMMARY_INSTRUCTIONS,
    BRIEF_SENTENCES,
    SUMMARY_TYPE_BRIEF,
)


def test_brief_instruction_is_built_from_brief_sentences() -> None:
    """Catches: a change to the sentence range that leaves the prompt unchanged, or vice versa."""
    brief = _SUMMARY_INSTRUCTIONS[SUMMARY_TYPE_BRIEF]

    assert brief == (
        "Summarize the document below in one concise paragraph (3-5 sentences), "
        "focusing on the main topic, key findings, and conclusions."
    )
    assert f"({BRIEF_SENTENCES[0]}-{BRIEF_SENTENCES[1]} sentences)" in brief
