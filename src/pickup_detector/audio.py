"""Turns a recording into heard clips, with Silero VAD and Whisper. Needs the `audio` extra.

The heavy packages are imported when first used, so the rest of the library works without them.
"""

import importlib
from collections import deque
from collections.abc import Callable, Iterator
from types import ModuleType

import numpy as np

from .classifier import ChatModel
from .clips import CHUNK_SAMPLES, SAMPLE_RATE, Clip, ClipBuilder, Label
from .decide import HeardClip
from .prompts import read_prompt

# Set for phone audio, where speech is quiet after decoding and the model is less sure than on clean audio.
SPEECH_PROBABILITY = 0.35
SILENCE_LOUDNESS = 0.001
NO_VOICE_PROBABILITY = 0.05
RECENT_VOICE_PROBABILITY = 0.1
RECENT_CHUNKS = 50


class MissingAudioExtra(ImportError):
    """The optional audio packages are not installed."""


def _require(module: str) -> ModuleType:
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise MissingAudioExtra(
            f"the audio packages are not installed ({module} is missing). "
            "Install the 'audio' extra, from a checkout with: uv sync --extra audio"
        ) from error


def load_audio(path: str) -> np.ndarray:
    """Read a file as mono float32 at 16 kHz."""
    return _require("faster_whisper").decode_audio(path, sampling_rate=SAMPLE_RATE)


def silero_speech_probability() -> Callable[[np.ndarray], float]:
    torch, silero_vad = _require("torch"), _require("silero_vad")
    model = silero_vad.load_silero_vad(onnx=True)
    return lambda chunk: float(model(torch.from_numpy(chunk), SAMPLE_RATE))


def whisper_transcriber(model_name: str) -> Callable[[np.ndarray], str]:
    model = _require("faster_whisper").WhisperModel(model_name, device="cpu", compute_type="int8")

    def transcribe(audio: np.ndarray) -> str:
        # Conditioning on earlier text makes Whisper repeat itself over music.
        segments, _ = model.transcribe(
            audio, language="en", temperature=0.0, condition_on_previous_text=False
        )
        return " ".join(segment.text.strip() for segment in segments)

    return transcribe


class ChunkLabeller:
    """Labels 32 ms chunks as silence, music or speech from a voice probability and the loudness."""

    def __init__(self, speech_probability: Callable[[np.ndarray], float]) -> None:
        self._speech_probability = speech_probability
        self._recent: deque[float] = deque(maxlen=RECENT_CHUNKS)

    def __call__(self, chunk: np.ndarray) -> Label:
        probability = self._speech_probability(chunk)
        self._recent.append(probability)
        if probability >= SPEECH_PROBABILITY:
            return Label.SPEECH
        loudness = float(np.sqrt(np.mean(chunk**2)))
        if loudness < SILENCE_LOUDNESS and probability < NO_VOICE_PROBABILITY:
            return Label.SILENCE
        # For about a second and a half after speech, any sound counts as silence. Otherwise the room noise
        # behind a person would pass for music and hold their "Hello?" open for seconds.
        voice_nearby = np.mean(self._recent) >= RECENT_VOICE_PROBABILITY
        return Label.SILENCE if voice_nearby else Label.MUSIC


def hear(
    audio: np.ndarray,
    label: Callable[[np.ndarray], Label],
    transcribe: Callable[[np.ndarray], str],
    chat: ChatModel | None = None,
) -> Iterator[HeardClip]:
    """Cut audio into clips and work out what each one says. Only `chat` sends anything out."""

    def listen_to(clip: Clip) -> HeardClip:
        samples = audio[round(clip.start_s * SAMPLE_RATE) : round(clip.end_s * SAMPLE_RATE)]
        transcript = transcribe(samples)
        if chat is None:
            return HeardClip(clip, transcript)
        model_reply = chat.read_prompt(transcript) if read_prompt(transcript).needs_model else None
        return HeardClip(clip, transcript, chat.classify(samples), model_reply)

    builder = ClipBuilder()
    for start in range(0, len(audio) - CHUNK_SAMPLES + 1, CHUNK_SAMPLES):
        if clip := builder.add(label(audio[start : start + CHUNK_SAMPLES])):
            yield listen_to(clip)
    if clip := builder.finish():
        yield listen_to(clip)
