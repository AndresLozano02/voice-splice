"""An offline stand-in for a voice vendor. It buzzes instead of talking, but it has pitch,
timbre, pace and loudness, which is all the pipeline measures. Used by the tests and the demo.
"""

import threading
import zlib
from dataclasses import dataclass

import numpy as np

from .audio import to_pcm16
from .script import tokens
from .speech import SAMPLE_RATE, Transcript, Word


@dataclass(frozen=True)
class Voice:
    pitch: float = 140.0
    brightness: float = 1.0  # stretches the resonances: a different "person"
    pace: float = 1.0  # above 1 is slower
    loudness: float = 0.1
    says: tuple[str, str] | None = None  # (word, what comes out instead)
    event: str | None = None


class SyntheticSpeech:
    """`voices[seed]` picks how each take comes out, so tests can script good and bad ones."""

    def __init__(self, voices: dict[int, Voice] | None = None):
        self.voices = voices or {}
        self._known: dict[int, Transcript] = {}
        self._lock = threading.Lock()

    def synthesize(self, text: str, seed: int) -> np.ndarray:
        voice = self.voices.get(seed, Voice())
        pieces, words, at = [np.zeros(SAMPLE_RATE // 5)], [], 0.2
        for raw in text.split():
            for token in tokens(raw):
                if voice.says and token == voice.says[0]:
                    token = voice.says[1]
                sound = _say(token, voice)
                seconds = len(sound) / SAMPLE_RATE
                words.append(Word(token, at, at + seconds))
                pause = 0.35 if raw[-1] in ".!?" else 0.06
                pieces += [sound, np.zeros(int(pause * SAMPLE_RATE))]
                at += seconds + int(pause * SAMPLE_RATE) / SAMPLE_RATE
        audio = np.concatenate(pieces)
        with self._lock:
            events = [voice.event] if voice.event else []
            self._known[_fingerprint(audio)] = Transcript(words, events)
        return audio

    def transcribe(self, audio: np.ndarray) -> Transcript:
        return self._known[_fingerprint(audio)]


def _fingerprint(audio: np.ndarray) -> int:
    return zlib.crc32(to_pcm16(audio).tobytes())


def _say(token: str, voice: Voice) -> np.ndarray:
    parts = []
    for letter in token:
        t = np.arange(int(0.07 * voice.pace * SAMPLE_RATE)) / SAMPLE_RATE
        code = zlib.crc32(letter.encode())
        resonances = np.array([300 + code % 500, 1000 + code // 7 % 1300]) * voice.brightness
        harmonics = np.arange(1, int(7000 / voice.pitch)) * voice.pitch
        gains = np.exp(-(((harmonics[:, None] - resonances) / 250) ** 2)).sum(axis=1) + 0.01
        parts.append((gains[:, None] * np.sin(2 * np.pi * harmonics[:, None] * t)).sum(axis=0))
    sound = np.concatenate(parts)
    edge = np.minimum(1, np.minimum(np.arange(len(sound)), np.arange(len(sound))[::-1]) / 200)
    return sound * edge * voice.loudness / np.sqrt(np.mean(sound**2))
