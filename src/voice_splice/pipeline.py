"""Approve a voice-over once, then produce personalised versions of it."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .audio import read_wav, to_wav_bytes
from .quality import Limits, Review, review_take
from .script import SLOT, expand, find_sentence, split_sentences, tokens
from .speech import SpeechError, SpeechProvider, Word
from .splice import bounds, loudness_gain, replace


@dataclass(frozen=True)
class Approved:
    """A take a person listened to and liked. Everything else is measured against it."""

    template: str
    audio: np.ndarray
    words: list[Word]

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "take.wav").write_bytes(to_wav_bytes(self.audio))
        data = {"template": self.template, "words": [asdict(w) for w in self.words]}
        (folder / "take.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")

    @classmethod
    def load(cls, folder: Path) -> "Approved":
        data = json.loads((folder / "take.json").read_text("utf-8"))
        return cls(
            data["template"], read_wav(folder / "take.wav"), [Word(**w) for w in data["words"]]
        )


@dataclass(frozen=True)
class Result:
    audio: np.ndarray | None  # None when no take was good enough
    reviews: dict[str, list[Review]]
    characters: int  # characters sent to text to speech
    characters_full: int  # what the same number of takes of the whole script would have sent

    def report(self) -> dict:
        return {
            "ok": self.audio is not None,
            "characters": self.characters,
            "characters_if_regenerated_in_full": self.characters_full,
            "sentences": {s: [r.to_dict() for r in rs] for s, rs in self.reviews.items()},
        }


def personalised_sentences(template: str) -> list[str]:
    sentences = [s for s in split_sentences(template) if SLOT in s]
    if not sentences:
        raise ValueError(f"The script needs at least one {SLOT}")
    if len(set(sentences)) < len(sentences):
        raise ValueError(f"Two sentences with {SLOT} are identical; reword one")
    for sentence in sentences:
        if sentence.count(SLOT) > 1:
            raise ValueError(f"Use {SLOT} once per sentence: {sentence!r}")
        if len(tokens(sentence.replace(SLOT, ""))) < 3:
            raise ValueError(f"Too few fixed words to compare voices: {sentence!r}")
    return sentences


def record_approved(provider: SpeechProvider, template: str, name: str, seed: int = 1) -> Approved:
    """Record the full script once. Listen to it before using it as the reference."""
    sentences = personalised_sentences(template)
    audio = provider.synthesize(template.replace(SLOT, name), seed)
    words = expand(provider.transcribe(audio).words)
    for sentence in sentences:
        if find_sentence(sentence, words) is None:
            raise SpeechError(f"This take does not say {sentence!r} as written; try another seed")
    return Approved(template, audio, words)


def personalise(
    provider: SpeechProvider,
    approved: Approved,
    name: str,
    *,
    takes: int = 3,
    limits: Limits | None = None,
) -> Result:
    if not tokens(name) or len(name) > 60:
        raise ValueError("The name must have letters and at most 60 characters")
    limits = limits or Limits()
    sentences = personalised_sentences(approved.template)
    reviews: dict[str, list[Review]] = {}
    chosen = []
    characters = 0

    def record(text: str, seed: int):
        audio = provider.synthesize(text, seed)
        transcript = provider.transcribe(audio)
        return audio, transcript, expand(transcript.words)

    for sentence in sentences:
        text = sentence.replace(SLOT, name)
        with ThreadPoolExecutor(max_workers=3) as pool:
            recorded = list(pool.map(record, [text] * takes, range(1, takes + 1)))
        characters += takes * len(text)
        reviews[sentence] = [
            review_take(
                n, sentence, name, approved.audio, approved.words, audio, transcript, words, limits
            )
            for n, (audio, transcript, words) in enumerate(recorded, 1)
        ]
        usable = [r for r in reviews[sentence] if r.usable]
        if usable:
            best = min(usable, key=lambda r: r.score)
            chosen.append((sentence, *recorded[best.take - 1]))

    full = takes * len(approved.template.replace(SLOT, name))
    if len(chosen) < len(sentences):
        return Result(None, reviews, characters, full)

    # Back to front, so replacing one sentence does not move the ones still to be replaced.
    output = approved.audio
    spots = [(find_sentence(s, approved.words), s, audio, words) for s, audio, _, words in chosen]
    for spot, sentence, audio, words in sorted(spots, key=lambda x: x[0].first, reverse=True):
        match = find_sentence(sentence, words)
        gain = loudness_gain(approved.audio, spot.fixed, audio, match.fixed)
        start, stop = bounds(audio, words, match.first, match.last)
        base_cut = bounds(approved.audio, approved.words, spot.first, spot.last)
        output = replace(output, base_cut, audio[start:stop] * gain)
    return Result(output, reviews, characters, full)
