import sys

import numpy as np
import pytest

from pickup_detector import Clip, HeardClip, Label, Verdict
from pickup_detector.audio import ChunkLabeller, MissingAudioExtra, hear, load_audio, whisper_transcriber
from pickup_detector.clips import CHUNK_SAMPLES

QUIET = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
LOUD = np.full(CHUNK_SAMPLES, 0.1, dtype=np.float32)


def label_all(chunks):
    """Label (loudness, voice probability) pairs, with the probability standing in for the model."""
    probabilities = iter([probability for _, probability in chunks])
    label = ChunkLabeller(lambda chunk: next(probabilities))
    return [label(chunk) for chunk, _ in chunks]


def test_labels_without_speech_around():
    assert label_all([(QUIET, 0.01)]) == [Label.SILENCE]
    assert label_all([(LOUD, 0.01)]) == [Label.MUSIC]
    assert label_all([(LOUD, 0.35)]) == [Label.SPEECH]


def test_room_noise_after_speech_is_not_music():
    labels = label_all([(LOUD, 0.9)] * 20 + [(LOUD, 0.01)] * 100)
    after = labels[20:]
    assert after[:15] == [Label.SILENCE] * 15
    assert after[-1] is Label.MUSIC


class FakeChat:
    def __init__(self):
        self.prompts = []

    def classify(self, audio):
        return Verdict.LIVE

    def read_prompt(self, transcript):
        self.prompts.append(transcript)
        return "raw answer"


def fake_call():
    """Three chunks of silence, then speech to the end of the audio. Loud means speech here."""
    audio = np.concatenate([QUIET] * 3 + [LOUD] * 40)
    return audio, lambda chunk: Label.SPEECH if chunk[0] else Label.SILENCE


def test_hear_cuts_and_transcribes_clips():
    audio, label = fake_call()
    lengths = []

    def transcribe(samples):
        lengths.append(len(samples))
        return "Hello?"

    assert list(hear(audio, label, transcribe)) == [HeardClip(Clip(0.096, 1.376, 0.096), "Hello?")]
    assert lengths == [40 * CHUNK_SAMPLES]


def test_hear_yields_clips_as_they_close():
    _, label = fake_call()
    audio = np.concatenate(([LOUD] * 40 + [QUIET] * 40) * 2)
    clips = [heard.clip for heard in hear(audio, label, lambda samples: "")]
    assert [clip.start_s for clip in clips] == [0, 2.56]


@pytest.mark.parametrize(
    ("transcript", "asked"), [("press 4 to keep your place press 5", True), ("To hold, press 1.", False)]
)
def test_the_chat_model_is_asked_about_unclear_prompts_only(transcript, asked):
    audio, label = fake_call()
    chat = FakeChat()
    (heard,) = hear(audio, label, lambda samples: transcript, chat)
    assert heard.verdict is Verdict.LIVE
    assert chat.prompts == ([transcript] if asked else [])
    assert heard.model_reply == ("raw answer" if asked else None)


def test_a_missing_extra_is_explained(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(MissingAudioExtra, match="uv sync --extra audio"):
        load_audio("call.wav")
    with pytest.raises(MissingAudioExtra):
        whisper_transcriber("base.en")
