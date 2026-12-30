"""Find a templated sentence inside a transcript, tolerating how the name was spelled."""

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from .speech import Word

SLOT = "{name}"
MAX_NAME_WORDS = 6


def tokens(text: str) -> list[str]:
    """Lowercase words without accents or punctuation, which transcripts are free to vary."""
    plain = "".join(
        c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c)
    )
    return re.findall(r"[^\W_]+", re.sub(r"['’]", "", plain))


def expand(words: list[Word]) -> list[Word]:
    """One entry per token, so 'twenty-one' lines up with ['twenty', 'one']."""
    out = []
    for word in words:
        parts = tokens(word.text)
        step = (word.end - word.start) / max(1, len(parts))
        out += [
            Word(part, word.start + k * step, word.start + (k + 1) * step)
            for k, part in enumerate(parts)
        ]
    return out


def split_sentences(template: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?…])\s+", template.strip()) if s]


@dataclass(frozen=True)
class Match:
    """Where a sentence sits in a list of words. `last` is inclusive."""

    first: int
    last: int
    fixed: list[Word]  # everything but the name: comparable between takes
    name: list[Word]


def find_sentence(sentence: str, words: list[Word]) -> Match | None:
    """Locate `sentence` in expanded `words`; the slot matches one to MAX_NAME_WORDS words."""
    before, after = (tokens(part) for part in sentence.split(SLOT))
    heard = [w.text for w in words]
    for first in range(len(heard)):
        if heard[first : first + len(before)] != before:
            continue
        slot = first + len(before)
        for end in range(slot + 1, min(slot + MAX_NAME_WORDS, len(heard)) + 1):
            if heard[end : end + len(after)] == after:
                stop = end + len(after)
                fixed = words[first:slot] + words[end:stop]
                return Match(first, stop - 1, fixed, words[slot:end])
    return None


def name_similarity(expected: str, heard: list[Word]) -> float:
    """1 is identical. Names are often transcribed with another spelling (Marianne, Mary Ann)."""
    return SequenceMatcher(
        None, "".join(tokens(expected)), "".join(w.text for w in heard)
    ).ratio()
