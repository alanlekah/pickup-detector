"""Turns a stream of labelled 32 ms chunks into speech clips.

A clip should hold one whole utterance. Closing it too early cuts sentences into pieces that nobody can
judge. Closing it too late is worse: a person who hears no answer hangs up within seconds.
"""

from dataclasses import dataclass
from enum import StrEnum

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 512
CHUNK_S = CHUNK_SAMPLES / SAMPLE_RATE

# A pause of 0.48 s ends an utterance.
PAUSE_CHUNKS = 15
# Announcements mixed over hold music arrive as short bursts of speech with seconds of music between them.
# While a clip is still a fragment, under 3 s from its start to the last speech in it, a gap that is mostly
# music may last 8 s.
STITCH_GAP_CHUNKS = 250
FRAGMENT_CHUNKS = 94
# If the music in such a gap stops as well, 1.5 s of silence ends the clip. Silence after music is when a
# person may start talking, and their words must not be glued to an old fragment.
MUSIC_STOPPED_CHUNKS = 47
# A click on the line, or the first syllable of "Hi", is often labelled music for a few chunks. Shorter
# than 0.5 s, it does not cancel the silence before it.
BLIP_CHUNKS = 16


class Label(StrEnum):
    SILENCE = "silence"
    MUSIC = "music"
    SPEECH = "speech"


@dataclass(frozen=True)
class Clip:
    """One utterance. Times are seconds since listening began.

    The end includes the gap that closed the clip, so "Hello?" lasts about a second. The time limits in
    `decide` are set for clips measured this way.
    """

    start_s: float
    end_s: float
    silence_before_s: float = 0.0

    @property
    def duration_s(self) -> float:
        return round(self.end_s - self.start_s, 3)


class ClipBuilder:
    def __init__(self) -> None:
        self._chunks_seen = 0
        self._start: int | None = None
        self._gap_music = 0
        self._gap_silence = 0
        self._silence_before = 0
        self._blip = 0

    def add(self, label: Label) -> Clip | None:
        """Take the next chunk. Returns a clip when this chunk ends one."""
        self._chunks_seen += 1
        if label is Label.SPEECH:
            if self._start is None:
                self._start = self._chunks_seen - 1
            self._gap_music = self._gap_silence = 0
            return None
        if self._start is None:
            self._track_silence(label)
            return None
        if label is Label.SILENCE:
            self._gap_silence += 1
        else:
            self._gap_music += 1
        return self.finish() if self._gap_is_over(self._start) else None

    def finish(self) -> Clip | None:
        """Close the open clip, if there is one. Call this when the audio ends."""
        if self._start is None:
            return None
        clip = Clip(
            start_s=round(self._start * CHUNK_S, 3),
            end_s=round(self._chunks_seen * CHUNK_S, 3),
            silence_before_s=round(self._silence_before * CHUNK_S, 3),
        )
        self._start = None
        self._gap_music = self._gap_silence = 0
        self._silence_before = self._blip = 0
        return clip

    def _track_silence(self, label: Label) -> None:
        if label is Label.SILENCE:
            self._silence_before += 1
            self._blip = 0
            return
        self._blip += 1
        if self._blip >= BLIP_CHUNKS:
            self._silence_before = 0

    def _gap_is_over(self, start: int) -> bool:
        gap = self._gap_music + self._gap_silence
        if self._gap_silence >= MUSIC_STOPPED_CHUNKS:
            return True
        is_fragment = self._chunks_seen - start - gap < FRAGMENT_CHUNKS
        stitching = is_fragment and self._gap_music >= self._gap_silence
        return gap >= (STITCH_GAP_CHUNKS if stitching else PAUSE_CHUNKS)
