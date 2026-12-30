"""The two things the pipeline needs from a speech vendor, independent of who provides them."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

SAMPLE_RATE = 24_000


class SpeechError(RuntimeError):
    """The vendor could not do what we asked."""


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Transcript:
    words: list[Word]
    events: list[str] = field(default_factory=list)  # laughter, sighs, etc.


class SpeechProvider(Protocol):
    def synthesize(self, text: str, seed: int) -> np.ndarray:
        """Mono float audio in [-1, 1] at SAMPLE_RATE."""
        ...

    def transcribe(self, audio: np.ndarray) -> Transcript: ...
