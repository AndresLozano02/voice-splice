"""Command line: approve a take, personalise it, or try everything offline."""

import argparse
import json
import os
import sys
from pathlib import Path

from .audio import to_wav_bytes
from .elevenlabs import ElevenLabs
from .pipeline import Approved, Result, personalise, record_approved
from .speech import SpeechError
from .synthetic import SyntheticSpeech, Voice

DEMO_SCRIPT = "Your table is ready. Hello {name}, welcome to the harbour. We saved you a window seat."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voice-splice", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    approve = commands.add_parser("approve", help="record the full script once, to listen to it")
    approve.add_argument("script", type=Path, help="text file with {name} where the name goes")
    approve.add_argument("--name", required=True, help="any name, only to have a complete take")
    approve.add_argument("--seed", type=int, default=1, help="change it to get another take")
    approve.add_argument("--out", type=Path, default=Path("approved"))

    render = commands.add_parser("render", help="personalise the approved take")
    render.add_argument("--name", required=True)
    render.add_argument("--approved", type=Path, default=Path("approved"))
    render.add_argument("--takes", type=int, default=3, choices=range(1, 7))
    render.add_argument("--out", type=Path, default=Path("out"))

    for command in (approve, render):
        command.add_argument("--voice", required=True, help="ElevenLabs voice id")
        command.add_argument("--language", help="ISO 639-1 code for the transcription")

    demo = commands.add_parser("demo", help="run offline with a synthetic voice, no API key")
    demo.add_argument("--name", default="Marianne")
    demo.add_argument("--out", type=Path, default=Path("demo"))

    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            return _demo(args)
        key = os.environ.get("ELEVENLABS_API_KEY")
        if not key:
            raise ValueError("Set ELEVENLABS_API_KEY, or try `voice-splice demo`")
        provider = ElevenLabs(key, args.voice, language=args.language)
        if args.command == "approve":
            template = args.script.read_text("utf-8").strip()
            record_approved(provider, template, args.name, args.seed).save(args.out)
            print(f"Listen to {args.out / 'take.wav'} before you render from it.")
            return 0
        result = personalise(provider, Approved.load(args.approved), args.name, takes=args.takes)
        return _deliver(result, args.out)
    except (SpeechError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _demo(args) -> int:
    provider = SyntheticSpeech(
        {
            2: Voice(pitch=190),  # too excited
            3: Voice(says=("welcome", "welcomed")),  # wrong word
            4: Voice(pitch=143, loudness=0.05),  # good, only quieter
        }
    )
    approved = record_approved(provider, DEMO_SCRIPT, "Alex", seed=1)
    approved.save(args.out)
    provider.voices[1] = Voice(event="(laughter)")
    return _deliver(personalise(provider, approved, args.name, takes=4), args.out)


def _deliver(result: Result, folder: Path) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result.report(), ensure_ascii=False, indent=2)
    (folder / "report.json").write_text(report, "utf-8")
    for sentence, reviews in result.reviews.items():
        print(sentence)
        for r in reviews:
            verdict = "; ".join(r.problems) or f"usable, score {r.score:.2f}"
            print(f"  take {r.take}: {verdict}")
    output = folder / "personalised.wav"
    if result.audio is None:
        output.unlink(missing_ok=True)  # never leave an older file looking like this result
        print("No take was good enough. Nothing was written; see report.json.")
        return 1
    output.write_bytes(to_wav_bytes(result.audio))
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
