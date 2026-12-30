"""Audio files and the measurements used to compare two takes of the same voice."""

import io
import wave
from pathlib import Path

import numpy as np

from .speech import SAMPLE_RATE

HOP = SAMPLE_RATE // 100  # 10 ms
WINDOW = 1024
PITCH_RANGE_HZ = (70, 420)


def from_pcm16(data: bytes) -> np.ndarray:
    return np.frombuffer(data, "<i2").astype(np.float64) / 32768


def to_pcm16(audio: np.ndarray) -> np.ndarray:
    return np.clip(np.round(audio * 32768), -32768, 32767).astype("<i2")


def to_wav_bytes(audio: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(to_pcm16(audio).tobytes())
    return buffer.getvalue()


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as file:
        if (file.getnchannels(), file.getsampwidth(), file.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError(f"{path} must be mono, 16-bit, {SAMPLE_RATE} Hz")
        return from_pcm16(file.readframes(file.getnframes()))


def cut(audio: np.ndarray, start: float, end: float) -> np.ndarray:
    return audio[max(0, int(start * SAMPLE_RATE)) : max(0, int(end * SAMPLE_RATE))]


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0


def frames(audio: np.ndarray, size: int) -> np.ndarray:
    if len(audio) < size:
        audio = np.pad(audio, (0, size - len(audio)))
    return np.lib.stride_tricks.sliding_window_view(audio, size)[::HOP]


def median_pitch(audio: np.ndarray, threshold: float = 0.15) -> float | None:
    """Median fundamental frequency over voiced frames (YIN), or None if nothing is voiced."""
    shortest = SAMPLE_RATE // PITCH_RANGE_HZ[1]
    longest = SAMPLE_RATE // PITCH_RANGE_HZ[0]
    pitches = []
    for frame in frames(audio, WINDOW + longest):
        if rms(frame) < 1e-3:
            continue
        lagged = np.lib.stride_tricks.sliding_window_view(frame, WINDOW)[: longest + 1]
        difference = ((lagged[0] - lagged) ** 2).sum(axis=1)[1:]
        lags = np.arange(1, longest + 1)
        normalised = difference * lags / np.maximum(np.cumsum(difference), 1e-12)
        candidates = np.flatnonzero(normalised[shortest - 1 :] < threshold)
        if not len(candidates):
            continue
        lag = candidates[0] + shortest - 1
        while lag + 1 < longest and normalised[lag + 1] < normalised[lag]:
            lag += 1  # walk down to the bottom of the dip
        pitches.append(SAMPLE_RATE / (lag + 1))
    return float(np.median(pitches)) if pitches else None


def _mel_filters(bands: int = 32, low: float = 120, high: float = 7600) -> np.ndarray:
    def to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    edges = 700 * (10 ** (np.linspace(to_mel(low), to_mel(high), bands + 2) / 2595) - 1)
    hz = np.fft.rfftfreq(WINDOW, 1 / SAMPLE_RATE)
    rising = (hz - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    falling = (edges[2:, None] - hz) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0, np.minimum(rising, falling))


_MEL = _mel_filters()


def mel_spectrum(audio: np.ndarray) -> np.ndarray:
    """Log-mel spectrum in dB, one row per 10 ms. Normalised so loudness does not count."""
    audio = audio / max(rms(audio), 1e-6)
    power = np.abs(np.fft.rfft(frames(audio, WINDOW) * np.hanning(WINDOW), axis=1)) ** 2
    return 10 * np.log10(power @ _MEL.T + 1e-3)


def timbre_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Average dB difference between two recordings of the same word, aligned in time (DTW).

    Alignment matters: a word said slightly slower should not count as a different voice.
    """
    left, right = mel_spectrum(a), mel_spectrum(b)
    local = np.sqrt(((left[:, None] - right[None]) ** 2).mean(axis=2))
    rows, columns = local.shape
    cost = np.full((rows + 1, columns + 1), np.inf)
    steps = np.zeros((rows + 1, columns + 1))
    cost[0, 0] = 0
    for i in range(1, rows + 1):
        for j in range(1, columns + 1):
            previous = min((i - 1, j - 1), (i - 1, j), (i, j - 1), key=lambda at: cost[at])
            cost[i, j] = cost[previous] + local[i - 1, j - 1]
            steps[i, j] = steps[previous] + 1
    return float(cost[rows, columns] / steps[rows, columns])
