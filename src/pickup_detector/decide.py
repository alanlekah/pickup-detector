"""Decides, clip by clip, whether a real person is on the line.

No single signal is good enough. Audio classifiers call sung hold music and polished recordings "live".
Recordings use the words people use. Silence before speech is a strong hint, but voice bots pause too. The
detector weighs the three together and remembers what it heard shortly before.

The two mistakes do not cost the same amount of time. A false alarm interrupts the user once. A missed
person hangs up after a few seconds and the whole wait is lost. So one clip is enough when the evidence is
good, and otherwise the detector waits for one more.
"""

from dataclasses import dataclass, replace
from enum import StrEnum

from .clips import Clip
from .prompts import Reply, resolve_prompt
from .rules import (
    could_be_recorded,
    has_greeting_word,
    has_live_wording,
    is_bare_thanks,
    is_greeting,
    is_hail,
    is_lyrics,
    is_queue_script,
    is_voice_bot,
    normalize,
)

# Clip lengths include the gap that closed the clip (see `Clip`), about half a second.

# When a person picks up, the music stops, the line is quiet for a moment, then they speak.
PICKUP_SILENCE_S = 1.5
# Below this a clip is a word or two. Only a "Hello?" means anything at that length.
MIN_JUDGED_S = 1.0
MIN_GREETING_S = 1.5
# Music with vocals gets cut into short fragments that classifiers like to call live. Shorter clips do not
# count towards a run of live clips.
MIN_STREAK_CLIP_S = 2.0
LIVE_STREAK = 2
# After a long wait a person is more likely and more costly to miss, so one good clip will do.
LONG_HOLD_S = 90.0
LONG_HOLD_CLIP_S = 3.0
# With no classifier verdict, words alone can decide, but only after a while on hold.
WORDS_ONLY_HOLD_S = 60.0
NO_TRANSCRIPT_CLIP_S = 3.5

# After one live-sounding clip, the next words within this window come from the same person.
REP_WINDOW_S = 30.0
MIN_REP_CLIP_S = 1.2
# People who hear nothing say "Hello?" again within seconds. A "Hello." in a looped advert comes back
# minutes later.
HAIL_WINDOW_S = 20.0
MAX_HAIL_CLIP_S = 1.6
# A voice bot keeps talking for a while, and its later lines may carry no telltale words.
BOT_WINDOW_S = 45.0
# Announcements repeat. Pressing the key again right away could be taken as input to the next menu.
REPLY_COOLDOWN_S = 45.0


class Verdict(StrEnum):
    """What an audio classifier made of a clip. UNKNOWN covers "no classifier" and "it failed"."""

    LIVE = "live"
    AUTOMATED = "automated"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class HeardClip:
    """A clip and everything known about it.

    `model_reply` is a language model's raw answer about a prompt, if one was asked (see `prompts`).
    """

    clip: Clip
    transcript: str | None = None
    verdict: Verdict = Verdict.UNKNOWN
    model_reply: str | None = None


@dataclass(frozen=True)
class Decision:
    """`person` is True when someone is on the line. Otherwise keep waiting, and send `reply` if set."""

    person: bool
    reason: str
    reply: Reply | None = None


class PickupDetector:
    """Judges the clips of one call, in order. Use a new detector for each call."""

    def __init__(self) -> None:
        self._person_found = False
        self._live_streak = 0
        self._last_rep_s: float | None = None
        self._last_hail_s: float | None = None
        self._last_bot_s: float | None = None
        self._last_reply_s: float | None = None

    def judge(self, heard: HeardClip) -> Decision:
        if self._person_found:
            return Decision(True, "a person is already on the line")
        clip, text = heard.clip, normalize(heard.transcript)
        prompt = resolve_prompt(text, heard.model_reply)
        if prompt.reply:
            # Only a recording asks for a key to stay in the queue, whatever the classifier thinks.
            decision = self._answer(clip, prompt.reply)
        else:
            decision = self._weigh(clip, text, heard.verdict)
            if prompt.reason and not decision.person:
                decision = replace(decision, reason=f"{decision.reason}; {prompt.reason}")
        if is_voice_bot(text):
            self._last_bot_s = clip.end_s
        self._person_found = decision.person
        return decision

    def _answer(self, clip: Clip, reply: Reply) -> Decision:
        self._live_streak = 0
        if _within(REPLY_COOLDOWN_S, self._last_reply_s, clip.end_s):
            return Decision(False, "stay-in-queue prompt, answered moments ago")
        self._last_reply_s = clip.end_s
        return Decision(False, "stay-in-queue prompt", reply)

    def _weigh(self, clip: Clip, text: str, verdict: Verdict) -> Decision:
        if clip.duration_s < MIN_JUDGED_S:
            return self._judge_short_clip(clip, text, verdict)
        if verdict is Verdict.AUTOMATED:
            return self._recording("classifier heard a recording")
        if is_queue_script(text):
            return self._recording("words of a queue message or voice bot")
        if is_lyrics(text):
            return self._recording("repeated line, as in a jingle")
        if is_bare_thanks(text):
            return self._recording("only a thank-you for holding, which recordings say too")

        after_silence = clip.silence_before_s >= PICKUP_SILENCE_S
        decide = self._speech_after_silence if after_silence else self._speech_after_music
        decision = decide(clip, text, verdict)
        return decision if decision.person else self._follow_up(clip, text, verdict, decision)

    def _recording(self, reason: str) -> Decision:
        self._live_streak = 0
        return Decision(False, reason)

    def _judge_short_clip(self, clip: Clip, text: str, verdict: Verdict) -> Decision:
        if not is_hail(text):
            return Decision(False, "too short to judge")
        if reason := self._is_expected_hail(clip):
            return Decision(True, reason)
        if clip.silence_before_s >= PICKUP_SILENCE_S and verdict is Verdict.LIVE:
            return Decision(True, "someone checking the line after a silence, classifier says live")
        return Decision(False, "one hello is not enough, listening for another")

    def _is_expected_hail(self, clip: Clip) -> str | None:
        """Why this "Hello?" must be a person, if something just before it says so."""
        previous, self._last_hail_s = self._last_hail_s, clip.end_s
        if _within(REP_WINDOW_S, self._last_rep_s, clip.end_s):
            return "someone checking the line right after a live clip"
        if _within(HAIL_WINDOW_S, previous, clip.end_s):
            return "someone checking the line for the second time"
        return None

    def _speech_after_silence(self, clip: Clip, text: str, verdict: Verdict) -> Decision:
        if _within(BOT_WINDOW_S, self._last_bot_s, clip.end_s) and not is_greeting(text):
            return Decision(False, "a voice bot spoke moments ago, waiting for a greeting")
        if clip.duration_s < MIN_STREAK_CLIP_S and not has_greeting_word(text):
            return Decision(False, "short clip that is not a greeting")
        said = "classifier says live" if verdict is Verdict.LIVE else "no classifier verdict"
        return Decision(True, f"speech after {clip.silence_before_s:.1f} s of silence, {said}")

    def _speech_after_music(self, clip: Clip, text: str, verdict: Verdict) -> Decision:
        if verdict is Verdict.UNKNOWN:
            return _judge_words_alone(clip, text)
        if clip.duration_s >= MIN_GREETING_S and is_greeting(text):
            return Decision(True, "a person's greeting, classifier says live")
        if clip.duration_s < MIN_STREAK_CLIP_S:
            return Decision(False, "sounds live, but too short to count")
        self._live_streak += 1
        if self._live_streak >= LIVE_STREAK:
            return Decision(True, f"{self._live_streak} live clips in a row")
        if clip.end_s >= LONG_HOLD_S and clip.duration_s >= LONG_HOLD_CLIP_S:
            return Decision(True, "a long live clip after a long hold")
        return Decision(False, "sounds live, waiting for a second clip")

    def _follow_up(self, clip: Clip, text: str, verdict: Verdict, waiting: Decision) -> Decision:
        """Turn a "not yet" into a yes when it continues what a person said just before."""
        if clip.duration_s < MAX_HAIL_CLIP_S and is_hail(text) and (reason := self._is_expected_hail(clip)):
            return Decision(True, reason)
        if verdict is not Verdict.LIVE:
            return waiting
        if _within(REP_WINDOW_S, self._last_rep_s, clip.end_s):
            return Decision(True, "second live clip within moments")
        after_bot = is_voice_bot(text) or _within(BOT_WINDOW_S, self._last_bot_s, clip.end_s)
        if clip.duration_s >= MIN_REP_CLIP_S and not after_bot:
            self._last_rep_s = clip.end_s
        return waiting


def _judge_words_alone(clip: Clip, text: str) -> Decision:
    if clip.end_s < WORDS_ONLY_HOLD_S or clip.duration_s < LONG_HOLD_CLIP_S:
        return Decision(False, "no classifier verdict, and too early or too short to go by words")
    if not text:
        if clip.end_s >= LONG_HOLD_S and clip.duration_s >= NO_TRANSCRIPT_CLIP_S:
            return Decision(True, "long speech after a long hold, with no transcript and no verdict")
        return Decision(False, "no classifier verdict and no transcript")
    if could_be_recorded(text):
        return Decision(False, "no classifier verdict, and the words fit a recording")
    if has_live_wording(text):
        return Decision(True, "words of a live person after a long hold")
    return Decision(False, "no classifier verdict, and the words prove nothing")


def _within(window_s: float, earlier_s: float | None, now_s: float) -> bool:
    return earlier_s is not None and 0.0 <= now_s - earlier_s <= window_s
