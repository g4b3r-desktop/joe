from __future__ import annotations

import re
from collections.abc import Callable

from joe.audio_chunks import split_text_into_phrases


_PORTUGUESE_TITLE_ABBREVIATION = re.compile(
    r"\b(?:dr|dra|sr|sra|srta|prof|profa)\.",
    re.IGNORECASE,
)
_PROTECTED_DOT = "\uE100"


def _source_words(sentence: str) -> list[str]:
    """Keep the Brazilian currency marker attached to its amount when chunking."""
    words = sentence.split()
    units: list[str] = []
    index = 0
    while index < len(words):
        word = words[index]
        if word.casefold() == "r$" and index + 1 < len(words):
            units.append(f"{word} {words[index + 1]}")
            index += 2
        else:
            units.append(word)
            index += 1
    return units


def prepare_shortcut_phrases(
    source_text: str,
    *,
    max_chars: int,
    language: str,
    prepare_for_speech: Callable[[str], str],
) -> tuple[list[str], list[str]]:
    """Return source phrases for display and their independently prepared TTS copies.

    Splitting the source first keeps the shortcut's visible phrase labels faithful to
    what the user copied. The prepared copy is measured when splitting long phrases,
    so expansions such as dates, numbers and acronyms still respect the configured
    chunk size whenever a word boundary permits it.
    """
    source = str(source_text or "").strip()
    if not source:
        return [], []
    if max_chars < 40:
        raise ValueError("O tamanho das frases precisa ser de pelo menos 40 caracteres.")

    # In Portuguese, title abbreviations are expanded by the TTS normalizer.
    # Protect their dots while finding source sentence boundaries, then restore them
    # before preparing each phrase. This avoids producing a standalone "Dr." row.
    protected_source = source
    if language == "portuguese":
        protected_source = _PORTUGUESE_TITLE_ABBREVIATION.sub(
            lambda match: match.group(0)[:-1] + _PROTECTED_DOT,
            protected_source,
        )

    sentence_limit = max(40, len(protected_source) + 1)
    source_sentences = split_text_into_phrases(
        protected_source,
        max_chars=sentence_limit,
    )

    display_phrases: list[str] = []
    speech_phrases: list[str] = []

    def append_phrase(words: list[str]) -> None:
        display_text = " ".join(words).replace(_PROTECTED_DOT, ".")
        if display_text:
            display_phrases.append(display_text)
            speech_phrases.append(prepare_for_speech(display_text))

    for sentence in source_sentences:
        words = _source_words(sentence.replace(_PROTECTED_DOT, "."))
        current: list[str] = []
        for word in words:
            candidate = " ".join((*current, word))
            if current and len(prepare_for_speech(candidate)) > max_chars:
                append_phrase(current)
                current = [word]
            else:
                current.append(word)
        if current:
            append_phrase(current)

    return display_phrases, speech_phrases
