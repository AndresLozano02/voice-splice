# voice-splice

Personalise an approved voice-over by regenerating **only the sentence that contains the name**, and
reject any take that does not match the original voice.

Generating the whole script for every person costs more and changes the delivery each time, so
someone has to listen to each result. Here a person approves one recording. Each new name produces a
few short takes with ElevenLabs, the code measures them against the approved one, and the best is
spliced in. Every sample outside that sentence stays identical.

```mermaid
flowchart LR
  A[Approved take] --> D
  N[Name] --> B[Text to speech<br/>N takes of one sentence]
  B --> C[Speech to text<br/>words, times, events]
  C --> D{Same words, timbre,<br/>pitch and pace?}
  D -- none passes --> R[No audio, report says why]
  D -- best take --> S[Match loudness,<br/>cut in the pauses, crossfade]
  S --> O[Personalised audio]
```

## Try it without an API key

```sh
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
voice-splice demo
```

The demo uses a synthetic voice that buzzes instead of talking, with four takes, three of them bad:

```
Hello {name}, welcome to the harbour.
  take 1: unexpected sounds: (laughter)
  take 2: pitch is too different
  take 3: did not say the sentence as written
  take 4: usable, score 1.94
Wrote demo/personalised.wav
```

## With ElevenLabs

```sh
export ELEVENLABS_API_KEY=...
echo "Your table is ready. Hello {name}, welcome to the harbour. We saved you a window seat." > script.txt
voice-splice approve script.txt --name Alex --voice <voice-id>    # listen to approved/take.wav
voice-splice render --name Marianne --voice <voice-id>            # writes out/personalised.wav
```

## How a take is judged

| Check | How | Default limit |
|---|---|---|
| Words | Scribe transcript must match; only the name may be spelled differently | exact |
| Name | similarity between the name asked for and the one heard | 0.5 |
| Sounds | any audio event, such as laughter | none |
| Timbre | log-mel distance after aligning each word in time (DTW) | 7.5 dB |
| Pitch | YIN, median shift over the shared words | 2.5 semitones |
| Pace | duration of the shared words | 0.85–1.22× |

Only words present in both recordings are compared, because the new name has no reference. The limits
are starting points: calibrate them with takes you know are good.

## Design

- [`speech.py`](src/voice_splice/speech.py) defines the two operations needed from a vendor. The
  pipeline does not know about HTTP, which is why it can be tested offline.
- [`elevenlabs.py`](src/voice_splice/elevenlabs.py) retries busy and server errors, honours
  `Retry-After`, and fails at once on a bad key or request.
- If no take passes, no audio is written. The caller gets a reason per take instead of a bad result.
- `report.json` records every measurement and the characters sent.

## Limits

- Tests use the synthetic voice and a mocked API. They prove the logic, not how natural a real voice
  sounds; that still needs a listener.
- The name must be in a sentence with at least three other words, once per sentence.
- Write numbers as words, since a transcript may return digits.

Built with Claude Code.
