"""ElevenLabs implementation of SpeechProvider: text to speech plus Scribe for checking it."""

import time
from collections.abc import Callable

import httpx
import numpy as np

from .audio import from_pcm16, to_wav_bytes
from .speech import SAMPLE_RATE, SpeechError, Transcript, Word

RETRY_STATUS = {429, 500, 502, 503, 504}


class ElevenLabs:
    def __init__(
        self,
        api_key: str,
        voice_id: str,
        *,
        tts_model: str = "eleven_v3",
        stt_model: str = "scribe_v2",
        language: str | None = None,
        voice_settings: dict | None = None,
        attempts: int = 4,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.voice_id, self.tts_model, self.stt_model = voice_id, tts_model, stt_model
        self.language, self.voice_settings = language, voice_settings
        self._attempts, self._sleep = attempts, sleep
        self._http = httpx.Client(
            base_url="https://api.elevenlabs.io",
            headers={"xi-api-key": api_key},
            timeout=120,
            transport=transport,
        )

    def synthesize(self, text: str, seed: int) -> np.ndarray:
        body: dict = {"text": text, "model_id": self.tts_model, "seed": seed}
        if self.voice_settings:
            body["voice_settings"] = self.voice_settings
        response = self._post(
            f"/v1/text-to-speech/{self.voice_id}",
            params={"output_format": f"pcm_{SAMPLE_RATE}"},
            json=body,
        )
        return from_pcm16(response.content)

    def transcribe(self, audio: np.ndarray) -> Transcript:
        data = {
            "model_id": self.stt_model,
            "timestamps_granularity": "word",
            "tag_audio_events": "true",
        }
        if self.language:
            data["language_code"] = self.language
        response = self._post(
            "/v1/speech-to-text",
            data=data,
            files={"file": ("take.wav", to_wav_bytes(audio), "audio/wav")},
        )
        tokens = response.json().get("words", [])
        return Transcript(
            words=[
                Word(t["text"], float(t["start"]), float(t["end"]))
                for t in tokens
                if t["type"] == "word" and t["start"] is not None and t["end"] is not None
            ],
            events=[t["text"] for t in tokens if t["type"] == "audio_event"],
        )

    def _post(self, url: str, **kwargs) -> httpx.Response:
        """POST, retrying only what can succeed next time. A 401 or 422 fails at once."""
        reason, wait = "", 0.0
        for attempt in range(self._attempts):
            if wait:
                self._sleep(wait)
            wait = 2.0**attempt
            try:
                response = self._http.post(url, **kwargs)
            except httpx.TransportError as error:
                reason = type(error).__name__
                continue
            if response.is_success:
                return response
            reason = f"HTTP {response.status_code}: {response.text[:300]}"
            if response.status_code not in RETRY_STATUS:
                break
            retry_after = response.headers.get("retry-after", "")
            if retry_after.isdigit():
                wait = min(float(retry_after), 60.0)
        raise SpeechError(f"ElevenLabs {url} failed: {reason}")
