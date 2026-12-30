"""Replace one stretch of a recording with another, leaving every other sample untouched."""

import numpy as np

from .audio import HOP, cut, rms
from .speech import SAMPLE_RATE, Word

FADE = SAMPLE_RATE // 100  # 10 ms
EDGE = 0.15  # seconds of room kept around the first and last word of a recording


def quietest(audio: np.ndarray, start: float, end: float) -> int:
    """Sample index of the quietest 10 ms between two times: the safest place to cut."""
    first, last = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
    options = range(first, max(first + 1, last - HOP + 1), HOP // 4)
    return min(options, key=lambda i: rms(audio[i : i + HOP])) + HOP // 2


def bounds(audio: np.ndarray, words: list[Word], first: int, last: int) -> tuple[int, int]:
    """Cut points around words[first..last], inside the pauses that surround them."""
    length = len(audio) / SAMPLE_RATE
    before = words[first - 1].end if first else max(0.0, words[first].start - EDGE)
    after = words[last + 1].start if last + 1 < len(words) else min(length, words[last].end + EDGE)
    start = quietest(audio, before, words[first].start)
    stop = quietest(audio, words[last].end, after)
    return min(start, len(audio)), min(stop, len(audio))


def loudness_gain(
    approved: np.ndarray, approved_words: list[Word], take: np.ndarray, take_words: list[Word]
) -> float:
    """Gain that makes the take as loud as the approved one, judged on the words they share."""

    def level(audio, words):
        return rms(np.concatenate([cut(audio, w.start, w.end) for w in words]))

    return level(approved, approved_words) / max(level(take, take_words), 1e-6)


def replace(
    base: np.ndarray, base_cut: tuple[int, int], insert: np.ndarray
) -> np.ndarray:
    """Put `insert` where base[start:stop] was, crossfading over the replaced audio."""
    start, stop = base_cut
    insert = insert.copy()
    fade = min(FADE, len(insert) // 2, stop - start)
    ramp = np.linspace(0, 1, fade)
    if fade:
        insert[:fade] = insert[:fade] * ramp + base[start : start + fade] * (1 - ramp)
        insert[-fade:] = insert[-fade:] * (1 - ramp) + base[stop - fade : stop] * ramp
    return np.concatenate([base[:start], insert, base[stop:]])
