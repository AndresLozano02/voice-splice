import json

import httpx
import numpy as np
import pytest

from voice_splice.elevenlabs import ElevenLabs
from voice_splice.speech import SpeechError


def client(handler):
    waits = []
    transport = httpx.MockTransport(handler)
    return ElevenLabs("test-key", "voice-1", transport=transport, sleep=waits.append), waits


def test_synthesize_asks_for_raw_audio():
    def handler(request):
        assert request.url.path == "/v1/text-to-speech/voice-1"
        assert request.url.params["output_format"] == "pcm_24000"
        assert request.headers["xi-api-key"] == "test-key"
        assert json.loads(request.content) == {"text": "Hi", "model_id": "eleven_v3", "seed": 7}
        return httpx.Response(200, content=np.array([0, 16384], "<i2").tobytes())

    api, _ = client(handler)
    assert api.synthesize("Hi", 7).tolist() == [0.0, 0.5]


def test_transcribe_separates_words_from_events():
    def handler(request):
        assert request.url.path == "/v1/speech-to-text"
        assert b"scribe_v2" in request.content and b"RIFF" in request.content
        words = [
            {"text": "Hi", "type": "word", "start": 0.1, "end": 0.3},
            {"text": " ", "type": "spacing", "start": 0.3, "end": 0.4},
            {"text": "(laughter)", "type": "audio_event", "start": 0.4, "end": 0.9},
        ]
        return httpx.Response(200, json={"words": words})

    api, _ = client(handler)
    transcript = api.transcribe(np.zeros(2400))
    assert [w.text for w in transcript.words] == ["Hi"]
    assert transcript.events == ["(laughter)"]


def test_retries_when_busy_and_respects_retry_after():
    replies = [
        httpx.Response(429, headers={"retry-after": "5"}),
        httpx.Response(503),
        httpx.Response(200, content=b"\0\0"),
    ]
    api, waits = client(lambda _: replies.pop(0))
    api.synthesize("Hi", 1)
    assert waits == [5.0, 2.0]


def test_does_not_retry_a_bad_key():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(401, text="invalid key")

    api, _ = client(handler)
    with pytest.raises(SpeechError, match="401"):
        api.synthesize("Hi", 1)
    assert len(calls) == 1


def test_gives_up_when_the_network_never_comes_back():
    def handler(request):
        raise httpx.ConnectError("down")

    api, waits = client(handler)
    with pytest.raises(SpeechError, match="ConnectError"):
        api.synthesize("Hi", 1)
    assert waits == [1.0, 2.0, 4.0]
