"""Decide whether a new take can sit next to the approved one without anyone noticing."""

from dataclasses import asdict, dataclass

import numpy as np

from .audio import cut, median_pitch, timbre_distance
from .script import find_sentence, name_similarity
from .speech import Transcript, Word


@dataclass(frozen=True)
class Limits:
    """Starting points, not universal truths: calibrate them with takes you know are good."""

    timbre_db: float = 7.5
    pitch_semitones: float = 2.5
    pace: tuple[float, float] = (0.85, 1.22)
    name_similarity: float = 0.5


@dataclass
class Review:
    take: int
    problems: list[str]
    timbre_db: float | None = None
    pitch_semitones: float | None = None
    pace: float | None = None
    heard_name: str = ""

    @property
    def usable(self) -> bool:
        return not self.problems

    @property
    def score(self) -> float:
        """Lower is closer to the approved take. Only meaningful when all metrics exist."""
        return self.timbre_db + abs(self.pitch_semitones) + 6 * abs(float(np.log2(self.pace)))

    def to_dict(self) -> dict:
        return {**asdict(self), "usable": self.usable}


def review_take(
    number: int,
    sentence: str,
    name: str,
    approved: np.ndarray,
    approved_words: list[Word],
    take: np.ndarray,
    transcript: Transcript,
    take_words: list[Word],
    limits: Limits,
) -> Review:
    """Compare only the words both takes share; the name itself has nothing to be compared to."""
    review = Review(number, [])
    if transcript.events:
        review.problems.append(f"unexpected sounds: {', '.join(transcript.events)}")

    reference = find_sentence(sentence, approved_words)
    match = find_sentence(sentence, take_words)
    if reference is None:
        raise ValueError(f"The approved take does not contain: {sentence!r}")
    if match is None:
        review.problems.append("did not say the sentence as written")
        return review
    if match.first != 0 or match.last != len(take_words) - 1:
        review.problems.append("said something before or after the sentence")

    review.heard_name = " ".join(w.text for w in match.name)
    if name_similarity(name, match.name) < limits.name_similarity:
        review.problems.append(f"the name sounded like {review.heard_name!r}")

    distances, shifts, weights = [], [], []
    for old, new in zip(reference.fixed, match.fixed, strict=True):
        a, b = cut(approved, old.start, old.end), cut(take, new.start, new.end)
        distances.append(timbre_distance(a, b))
        weights.append(old.end - old.start)
        pitch_a, pitch_b = median_pitch(a), median_pitch(b)
        if pitch_a and pitch_b:
            shifts.append(12 * np.log2(pitch_b / pitch_a))
    review.timbre_db = round(float(np.average(distances, weights=weights)), 2)
    review.pace = round(_seconds(match.fixed) / _seconds(reference.fixed), 2)
    if review.timbre_db > limits.timbre_db:
        review.problems.append("timbre is too different")
    if not limits.pace[0] <= review.pace <= limits.pace[1]:
        review.problems.append("too fast or too slow")
    if shifts:
        review.pitch_semitones = round(float(np.median(shifts)), 2)
        if abs(review.pitch_semitones) > limits.pitch_semitones:
            review.problems.append("pitch is too different")
    else:
        review.problems.append("no voiced speech to compare")
    return review


def _seconds(words: list[Word]) -> float:
    return sum(w.end - w.start for w in words)
