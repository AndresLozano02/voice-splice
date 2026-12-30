import numpy as np
import pytest

from voice_splice.audio import to_pcm16
from voice_splice.pipeline import Approved, personalise, record_approved
from voice_splice.script import find_sentence
from voice_splice.speech import SAMPLE_RATE
from voice_splice.splice import bounds
from voice_splice.synthetic import SyntheticSpeech, Voice

SCRIPT = "Your table is ready. Hello {name}, welcome to the harbour. We saved you a window seat."
SENTENCE = "Hello {name}, welcome to the harbour."


@pytest.fixture
def approved():
    return record_approved(SyntheticSpeech(), SCRIPT, "Alex")


def run(approved, *voices, name="Marianne"):
    provider = SyntheticSpeech(dict(enumerate(voices, 1)))
    return personalise(provider, approved, name, takes=len(voices))


def test_everything_outside_the_sentence_is_untouched(approved):
    result = run(approved, Voice())
    spot = find_sentence(SENTENCE, approved.words)
    start, stop = bounds(approved.audio, approved.words, spot.first, spot.last)
    tail = len(approved.audio) - stop
    assert np.array_equal(result.audio[:start], approved.audio[:start])
    assert np.array_equal(result.audio[-tail:], approved.audio[-tail:])
    assert len(result.audio) > len(approved.audio)  # Marianne is longer than Alex


@pytest.mark.parametrize(
    ("voice", "problem"),
    [
        (Voice(pitch=190), "pitch"),
        (Voice(brightness=1.6), "timbre"),
        (Voice(pace=1.5), "too fast or too slow"),
        (Voice(says=("welcome", "welcomed")), "as written"),
        (Voice(says=("marianne", "bob")), "the name sounded like"),
        (Voice(event="(laughter)"), "unexpected sounds"),
    ],
)
def test_bad_takes_are_rejected_with_a_reason(approved, voice, problem):
    result = run(approved, voice)
    assert result.audio is None
    assert problem in "; ".join(result.reviews[SENTENCE][0].problems)


def test_picks_the_closest_usable_take(approved):
    result = run(approved, Voice(pitch=190), Voice(pitch=155), Voice(pitch=142))
    usable = [r for r in result.reviews[SENTENCE] if r.usable]
    assert [r.take for r in usable] == [2, 3]
    assert min(usable, key=lambda r: r.score).take == 3


def test_a_quiet_take_is_brought_to_the_same_loudness(approved):
    normal, quiet = run(approved, Voice()), run(approved, Voice(loudness=0.03))
    assert np.allclose(normal.audio, quiet.audio, atol=2e-3)


def test_no_clicks_at_the_joins(approved):
    result = run(approved, Voice(pitch=145))
    assert np.abs(np.diff(result.audio)).max() <= 1.1 * np.abs(np.diff(approved.audio)).max()


def test_another_spelling_of_the_name_is_accepted(approved):
    assert run(approved, Voice(says=("marianne", "mariane"))).audio is not None


def test_two_personalised_sentences():
    script = "Hello {name}, welcome to the harbour. Sit down please. See you soon {name}, good night."
    approved = record_approved(SyntheticSpeech(), script, "Alex")
    result = run(approved, Voice(), name="Mary Ann")
    assert len(result.reviews) == 2
    expected = SyntheticSpeech().synthesize(script.replace("{name}", "Mary Ann"), 1)
    assert abs(len(result.audio) - len(expected)) < 0.3 * SAMPLE_RATE


def test_approved_take_survives_a_round_trip(approved, tmp_path):
    approved.save(tmp_path)
    loaded = Approved.load(tmp_path)
    assert loaded.words == approved.words
    assert np.array_equal(to_pcm16(loaded.audio), to_pcm16(approved.audio))


@pytest.mark.parametrize(
    "script",
    [
        "No slot here at all.",
        "Hi {name}.",
        "{name} and {name} are here.",
        "Good to see you {name}. Good to see you {name}.",
    ],
)
def test_unusable_scripts_are_refused_before_spending(script):
    with pytest.raises(ValueError):
        record_approved(SyntheticSpeech(), script, "Alex")


@pytest.mark.parametrize("name", ["", "...", "x" * 61])
def test_unusable_names_are_refused(approved, name):
    with pytest.raises(ValueError):
        run(approved, Voice(), name=name)
