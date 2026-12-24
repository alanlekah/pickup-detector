"""Asks a model whether a clip sounds like a person or a recording.

Anything with a `classify` method works. The adapter here talks to any chat endpoint that follows the
OpenAI format and accepts audio input. Whatever goes wrong, it answers UNKNOWN, and the detector falls back
to its other signals. A wrong verdict would be worse than none.
"""

import base64
import io
import json
import logging
import os
import re
import urllib.request
import wave
from typing import Protocol

import numpy as np

from .clips import SAMPLE_RATE
from .decide import Verdict

logger = logging.getLogger(__name__)

_CLASSIFY_INSTRUCTIONS = """You hear a short clip from a phone call in which the caller has been on hold.
Decide who is speaking.

live: a real person talking to the caller. Natural speech, a greeting, a question, breathing, room or
call-centre noise. After a long hold this may be only a few seconds, such as "hello" or "thanks for
holding, how can I help".

automated: a recording, a phone menu, a synthetic voice, an advert, or hold music, including music with
singing, rapping or a repeated slogan. Queue announcements that interrupt the music are automated even when
they open with "thank you for holding".

A one or two second piece of singing, a slogan or an advert is automated even though a voice is present.
"Thank you for holding" on its own with music still under it is automated.

Answer with one word: live or automated."""

_PROMPT_INSTRUCTIONS = """You read the transcript of one recorded phone queue prompt.
Decide what the caller must do to keep waiting in the live queue. Answer with JSON only:
{"action": "press" | "say" | "none", "value": "the key or word"}

Choose a key or word only if the prompt asks for it in order to stay on hold or keep the caller's place.
Never choose a callback, voicemail, hanging up or another department. If it is not clear, use "none"."""


class AudioClassifier(Protocol):
    def classify(self, audio: np.ndarray) -> Verdict:
        """Judge a clip of mono float32 audio at 16 kHz. Must not raise: UNKNOWN means "cannot tell"."""
        ...


class ChatModel:
    """An `AudioClassifier` backed by an OpenAI-compatible chat endpoint.

    Settings not passed in are read from PICKUP_BASE_URL, PICKUP_MODEL and PICKUP_API_KEY. The key may be
    left out for a local server that does not need one.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 10.0,
    ) -> None:
        base_url = base_url or os.environ.get("PICKUP_BASE_URL", "")
        self._model = model or os.environ.get("PICKUP_MODEL", "")
        self._api_key = api_key or os.environ.get("PICKUP_API_KEY", "")
        if not base_url.startswith(("https://", "http://")) or not self._model:
            raise ValueError("a chat model needs a base URL (http or https) and a model name")
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._timeout_s = timeout_s

    def classify(self, audio: np.ndarray) -> Verdict:
        clip = {"type": "input_audio", "input_audio": {"data": _wav_base64(audio), "format": "wav"}}
        question = {"type": "text", "text": "Is this live or automated?"}
        answer = self._ask(_CLASSIFY_INSTRUCTIONS, [clip, question], max_tokens=10)
        # Only a clean one-word answer counts. "Probably live" or "not live" is not a verdict.
        words = re.findall(r"\w+", (answer or "").lower())
        if words == ["live"]:
            return Verdict.LIVE
        if words == ["automated"]:
            return Verdict.AUTOMATED
        return Verdict.UNKNOWN

    def read_prompt(self, transcript: str) -> str | None:
        """The model's raw reading of an unclear prompt, for `prompts.resolve_prompt` to check."""
        return self._ask(_PROMPT_INSTRUCTIONS, transcript, max_tokens=80)

    def _ask(self, instructions: str, content: str | list[dict], max_tokens: int) -> str | None:
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": content},
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        request = urllib.request.Request(
            self._url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        if self._api_key:
            # "Unredirected" keeps the key from following a redirect to another host.
            request.add_unredirected_header("Authorization", f"Bearer {self._api_key}")
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                answer = json.load(response)["choices"][0]["message"]["content"]
            if not isinstance(answer, str):
                raise TypeError("the answer is not text")
            return answer
        except Exception as error:
            # Deliberately broad. A call is in progress, and no failure here may end the listening.
            logger.warning("chat model gave no answer: %s: %s", type(error).__name__, error)
            return None


def _wav_base64(audio: np.ndarray) -> str:
    samples = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(samples.tobytes())
    return base64.b64encode(buffer.getvalue()).decode("ascii")
