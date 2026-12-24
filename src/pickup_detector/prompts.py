"""Decides how to answer "press 1 to stay on the line".

The wrong key is worse than no key, because it can give up a place in the queue. A reply is only sent when
the words of the prompt tie a key, or a word to say, to staying in the queue. Options that leave the queue
(callback, voicemail, hanging up) are never taken.

The hard part is telling which words describe which key. Menus say "press 1 to hold" or "to hold, press 1",
mix the two, and speech recognizers drop or misplace the punctuation. So every way to pair keys with
descriptions is tried. A key is pressed only if it means "stay" in every believable pairing.

There is no end to the ways to offer a callback ("hold your place and we'll give you a buzz"), so a list of
them is never complete. A description only counts as "stay" when all of its words are known to go with
staying. One unknown word makes it unclear.

A language model may help with one thing: when a prompt is unclear, it may choose between the candidates
found here. The candidates come from the prompt alone, so nothing the model says can add a key, a word or an
option that is known to leave the queue.
"""

import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum, StrEnum
from itertools import product
from typing import NamedTuple, Self

from .rules import any_of, normalize

_KEYS = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "star": "*",
    "pound": "#",
    "hash": "#",
    "any key": "1",
    "won": "1",  # What speech recognition can make of "one".
}


_SAYABLE = {"yes": "yes", "yeah": "yes", "continue": "continue"}

_INSTRUCTION = any_of(
    r"(?:(?:press|enter|dial|hit|punch|push|tap)(?:p?ing|ting)?|"
    r"(?:select|choose|choosing|selecting)(?! one option))"
    r" (?:or say )?(?:the )?(?:number |digit |option )?[#'\"]?"
    # Not the first digit of a longer number ("dial 9-1-1"), nor "one of the following options".
    rf"(?P<key>[0-9*](?![ -]?\d)|(?<=#)(?!\w)|{'|'.join(_KEYS)})(?! (?:of|time)\b)"
    r"['\"]?(?: (?:key|button|sign))?",
    # "Press 1 to hold, or 2 if you want a callback."
    rf"(?<=\bor )(?P<next_key>[0-9]|{'|'.join(_KEYS)})"
    rf"(?= (?:to|if|for)\b(?! (?:[0-9]|{'|'.join(_KEYS)})))",
    rf"(?:say|speak) \"?(?P<word>{'|'.join(_SAYABLE)})\"?",
    # An option we cannot take, but its description must not be read as another's.
    r"say \"?(?P<unsayable>call ?back|call me(?: back)?|text(?: me)?|hold|voice ?mail|message|agent|"
    r"representative)\"?",
)

_STAFF = (
    r"(?:agent|representative|rep|specialist|advisor|associate|operator|person|someone|somebody|"
    r"pharmacist|nurse|doctor|technician|receptionist|scheduler|consultant|manager|supervisor|"
    r"adviser|officer|assistor|banker|adjuster|clerk)s?"
)
_QUEUE = r"(?:line|hold|queue|que|cue|phone)"
_PLACE = (
    r"(?:(?:your|the|a|my) )?(?:current )?(?:place|spot|position)"
    r"(?: in (?:the |this |our )?(?:line|queue|que|cue))?"
)
_LOSING = r"(?:los(?:e|ing)|giv(?:e|ing) up|forfeit(?:ing)?)"
_REMOVED = rf"(?:be |being |getting )?removed from (?:the |this |our )?{_QUEUE}"
_HOLDING = r"(?:hold|wait|stay|remain|keep)(?:ing)?"
_NOT = (
    r"(?:no longer|(?<!why )not|no need|cannot|\w+n't|unable|avoid(?:ing)?|skip(?:ping)?|"
    r"bypass(?:ing)?|stop(?:ping)?|end|done|without|instead of|rather than|tired of|sick of|"
    r"enough of|forget|too busy|why(?! not))"
)
# The words that can stand between "not" and "hold": "do not want to continue to hold".
_NOT_YET_HOLDING = (
    r"(?:(?:able|any|be|care|continue|even|going|have|keep|like|longer|need|on|prefer|the|time|to|want|wish|"
    r"you|your) ){0,4}?"
)

_STAY = any_of(
    # "So that you do not lose your place."
    rf"(?:not|\w+n't|never|avoid|without|from) (?:to )?(?:{_LOSING} {_PLACE}|{_REMOVED})",
    r"(?:avoid|prevent) being disconnected",
    rf"(?:remain|stay)(?:ing)? (?:on|in) (?:(?:the|this|our) )?(?:\w+ )?{_QUEUE}",
    r"(?:remain|stay)(?:ing)? on (?:this|the|your) (?:current )?call",
    r"(?:remain|stay)(?:ing)? (?:holding|waiting|connected|with us)",
    r"(?:sit|hang) tight|stay put|stick around|bear with us|hang on(?=\W*$)",
    r"stay(?:ing)? (?:right )?where you are",
    r"stick with (?:us|(?:this|the|your) (?:current )?call)",
    r"(?:to|rather) (?:remain|stay|wait)(?=\W*$)",
    r"(?:to )?wait on (?:the line|hold)",
    r"(?:to )?continue (?:your wait|to queue|queue?ing)",
    r"(?:(?:continue|keep) (?:to )?)?(?:keep|hold)(?:ing)? your call",
    r"(?:continue|keep|carry on|go on) (?:to )?(?:hold|wait)(?:ing)?",
    r"(?:to )?(?:wait(?:ing)?|hang on)(?= for )",
    rf"(?:keep|hold|save|reserve|maintain|retain|hang on to)(?:ing)? {_PLACE}",
    r"(?:on |(?<=to ))hold",
    r"keep you (?:in|on) (?:the )?(?:queue|line)",
    r"still (?:there|with us|(?:here )?on the line|holding|waiting)",
)
_CALLBACK_WORDING = (
    r"call-?backs?",
    r"a call back",
    r"(?:call|phone|ring|text|contact|reach|notify|dial)(?:ing)? (?:you|me)",
    r"we(?:'ll| will| can)? (?:call|phone|ring|text)",
    rf"have (?:\w+ )?(?:us|{_STAFF}) (?:\w+ )?(?:call|phone|ring|text|contact)",
    r"(?:get|receive|request|schedule|return|give you)(?:ing)? (?:(?:a|an|your|the) )?(?:\w+ )?"
    r"(?:call|ring|text)",
    r"(?:your |be )(?:call returned|called|contacted|notified|texted)",
    r"(?:in touch|ring back|get back to you|reach out|text message|by text|virtual (?:hold|queue))",
    r"free up your (?:phone|line)",
    r"go about your day",
)
_NOT_HOLDING = rf"{_NOT} {_NOT_YET_HOLDING}{_HOLDING}"
# A recording that says one of these is about leaving, even if no key seems to go with it.
_OFFER = any_of(*_CALLBACK_WORDING, _NOT_HOLDING)
_LEAVE = any_of(
    *_CALLBACK_WORDING,
    r"call(?:ing)? (?:me |us )?back",
    r"voice ?mail(?:box)?",
    r"(?:leave|send|record) (?:us )?(?:a |the |your )?(?:message|name|number)",
    r"hang(?:ing)? ?up",
    r"disconnect(?:ing)?",
    r"end (?:this|the|your) (?:call|wait)",
    r"opt(?:ing)? out",
    r"cancel",
    r"(?:leave|exit|out of) (?:(?:the|this) )?(?:\w+ )?(?:queue|line)",
    r"remov(?:e|ed|ing) (?:\w+ )?from",
    rf"{_LOSING} {_PLACE}|step out",
    r"another (?:time|department)",
    r"(?:a )?different department",
    r"(?:call|try) (?:us )?(?:again|later)",
    r"do not call list",
    r"skip the (?:wait|hold)",
    r"inconvenient|(?:is|does)(?:n't| not) (?:work|convenient|for you)",
    _NOT_HOLDING,
)
# "Press 1 now, or your call will be disconnected" asks for the same as "to stay on the line".
_THREAT_MARK = "<threat>"
_CUT_OFF = r"(?:disconnect(?:ed)?|ended|end|terminated?|dropped|removed)"
_THREAT = re.compile(
    r",?\s*\b(?:or|otherwise)\b,? (?:(?:you|your call|this call|the call)(?:'ll| will)|we(?:'ll| will)) "
    rf"(?:be )?{_CUT_OFF}(?: (?:your|the|this) call)?",
    re.IGNORECASE,
)
_THREAT_FIRST = re.compile(
    r"\bif you (?:do not|don't) (?=press )(?P<press>[^.,;?!]{7,20}?),? "
    rf"(?:you|your call)(?:'ll| will) be {_CUT_OFF}",
    re.IGNORECASE,
)
# "If you do not press 1" says what happens without the key.
_NOT_PRESSING = re.compile(
    r"\b(?:do not|don't|without) (?:have to |need to )?press(?:ing)? (?:the )?\w+", re.IGNORECASE
)
# These say nothing about a key, although they contain words that would.
_IGNORED = any_of(
    r"(?:if you(?:'re| are) )?(?:do not|don't|never|not ready to|not want to) (?:hang up|disconnect)",
    r"(?:cannot|can't|unable to|not able to) offer (?:you )?(?:a |any )?(?:call ?backs?|voice ?mail)",
    r"(?:thank you|thanks) for (?:calling|holding|waiting|your patience)",
    r"while you(?:'re| are)? (?:still )?(?:continue to )?(?:on hold|(?:hold|wait)(?:ing)?)(?: on hold)?",
    # "Press 1 to hold, and your call will be answered in the order it was received."
    r"(?:your call|you|we)(?:'ll| will) be (?:answered|taken|connected|helped|served|with you)"
    r"(?: (?:shortly|soon|momentarily|as soon as possible|in turn|(?:in|by) (?:the|an?) .{0,30}?"
    r"(?:received|agent|representative)))?",
    r"(?:(?:so|to) )?(?:let us know|we know|confirm|tell us|make sure)(?: that| if)?"
    r"(?: (?:you|you're|you are))?(?= still)",
)

# "Not lose your place" contains a way to leave, so the ways to stay are tried first.
_STAY_OR_LEAVE = re.compile(f"(?P<stay>{_STAY.pattern})|(?P<leave>{_LEAVE.pattern})", re.IGNORECASE)
# "Want to" goes on with a purpose instead of starting one.
_PURPOSE = re.compile(r"\b(for|if|(?<!want )(?<!like )(?<!wish )(?<!continue )to)\b", re.IGNORECASE)
_FILLER = re.compile(
    r"(?:a|also|an|and|any|at|button|continue|just|key|keypad|now|on|or|otherwise|phone|please|"
    r"simply|so|telephone|the|then|time|to|us|yes|your)"
)
# Words that go with staying: "if you would like | to stay on the line | with us, please".
_STAYING_WORDS = re.compile(
    r"(?:am|are|as|be|been|by|can|confirm|current|currently|do|happy|here|i|immediately|in|is|it|keep|kindly|"
    r"like|line|long|may|must|need|next|of|order|our|possible|prefer|prepared|queue|rather|seconds?|should|"
    r"sure|that|there|this|want|we|we'll|we're|will|willing|wish|with|within|would|you|you'd|you're|yourself|\d+)"
)
# And those that say who the caller waits for: "to stay on the line | for the next agent".
_WAITED_FOR = re.compile(rf"(?:connected|first|live|member|next|available|speak|talk|team|{_STAFF})")
# "The next available customer care agent", but not "the next available appointment".
_NEXT_IN_TURN = re.compile(rf"(?:\w+ ){{0,6}}(?:next|available|{_STAFF})")
_SEPARATOR = re.compile(r"([.;?!]|,|\band\b|\bor\b)", re.IGNORECASE)

# Pairings times the keys and phrases in each: about 25 ms of work.
_MAX_WORK = 50_000
_LEAVES = "the prompt offers to leave the queue, nothing sent"


class Action(StrEnum):
    PRESS = "press"
    SAY = "say"


@dataclass(frozen=True)
class Reply:
    """What to send into the call: a key to press or a word to say."""

    action: Action
    value: str

    def __str__(self) -> str:
        return f"{self.action} {self.value}"


@dataclass(frozen=True)
class PromptDecision:
    reply: Reply | None
    reason: str
    candidates: tuple[Reply, ...] = ()

    @property
    def needs_model(self) -> bool:
        """True when a language model could settle the prompt. If it is false, asking one is pointless."""
        return self.reply is None and bool(self.candidates)


def read_prompt(transcript: str | None) -> PromptDecision:
    """Decide from the words alone."""
    text = _THREAT.sub(f" {_THREAT_MARK} ", _drop_repeats(normalize(transcript)))
    text = _THREAT_FIRST.sub(rf"\g<press> {_THREAT_MARK} ", text)
    text = _IGNORED.sub(" ", _NOT_PRESSING.sub(" ", text))
    found = _instructions(text)
    if not found:
        return PromptDecision(None, "")
    replies = [_reply(match) for match in found]
    starts = [0, *(match.end() for match in found)]
    ends = [*(match.start() for match in found), len(text)]
    gaps = [_read_gap(text[start:end]) for start, end in zip(starts, ends, strict=True)]
    size = len(replies) + sum(len(gap.phrases) for gap in gaps)
    if size * math.prod(len(gap.phrases) + 1 for gap in gaps[1:-1]) > _MAX_WORK:
        return PromptDecision(None, "too many options to tell apart, nothing sent")

    pairings = list(_pairings(gaps))
    believable = _believable(pairings)
    # "We can call you when it is your turn. To keep your place in line, press 1." That key is a callback.
    if any(pairing.ignores_offer for pairing in believable):
        return PromptDecision(None, _LEAVES)

    def replies_that(pairing: _Pairing, *effects: _Effect) -> set[Reply]:
        pairs = zip(replies, pairing.effects, strict=True)
        return {reply for reply, effect in pairs if reply and effect in effects}

    # Sure means: "stay" in some believable pairing, at worst "stay, and more" in the others, and never a
    # way to leave in any pairing that describes as many keys, whatever its punctuation.
    sure = set.union(*(replies_that(p, _Effect.STAYS) for p in believable))
    sure &= set.intersection(*(replies_that(p, _Effect.STAYS, _Effect.STAYS_AND_MORE) for p in believable))
    fullest = max(pairing.score.at_least for pairing in pairings)
    for pairing in pairings:
        if pairing.score.at_most >= fullest:
            sure -= replies_that(pairing, _Effect.LEAVES)
    # A key is heard more reliably than a word, so it goes first when the prompt takes either.
    for reply in sorted(filter(None, replies), key=lambda reply: reply.action is Action.SAY):
        if reply in sure:
            return PromptDecision(reply, "the prompt asks for this to stay in the queue")

    # A candidate stays in some believable pairing and leaves in none at all, believable or not.
    leaving = set.union(*(replies_that(p, _Effect.LEAVES) for p in pairings))
    maybe = (_Effect.STAYS, _Effect.STAYS_AND_MORE, _Effect.UNCLEAR)
    hopeful = set.union(*(replies_that(p, *maybe) for p in believable))
    candidates = tuple(reply for reply in dict.fromkeys(replies) if reply in hopeful - leaving)
    if candidates:
        return PromptDecision(None, "unclear which option stays in the queue, nothing sent", candidates)
    return PromptDecision(None, _LEAVES if leaving else "no option that stays in the queue, nothing sent")


def resolve_prompt(transcript: str | None, model_reply: str | None = None) -> PromptDecision:
    """`read_prompt`, with a language model's raw answer used only to pick between its candidates."""
    decision = read_prompt(transcript)
    if model_reply is None or not decision.needs_model:
        return decision
    answer = _parse_model_reply(model_reply)
    for candidate in decision.candidates:
        if answer == (candidate.action, candidate.value):
            return PromptDecision(candidate, "a language model picked this from the options in the prompt")
    return decision


def _instructions(text: str) -> list[re.Match[str]]:
    """Where the prompt asks for a key or word. "Or 2 to hold" only counts after a full "press 1"."""
    found = list(_INSTRUCTION.finditer(text))
    first = next((i for i, match in enumerate(found) if not match["next_key"]), len(found))
    return found[first:]


def _drop_repeats(text: str) -> str:
    """Speech recognition can loop on one sentence, which says no more than hearing it once."""
    sentences = re.split(r"(?<=[.?!]) ", text)
    before = [None, *sentences]
    return " ".join(s for s, last in zip(sentences, before, strict=False) if s != last)


class _Effect(Enum):
    """What pressing a key does, or what a phrase says it does."""

    STAYS = "stays"
    # "To stay on the line for billing, press 2" may be an option for billing.
    STAYS_AND_MORE = "stays and more"
    LEAVES = "leaves"
    OTHER = "other"
    UNCLEAR = "unclear"


class _Break(IntEnum):
    """How strongly two pieces of text are separated."""

    NONE = 0
    COMMA = 1
    SENTENCE = 2
    OR = 3


_BREAKS = {",": _Break.COMMA, "and": _Break.COMMA, "or": _Break.OR}


@dataclass(frozen=True)
class _Phrase:
    """`runs_on` marks one that may only be the end of the phrase before it: "to speak | to sales".

    `is_waiting` marks one that goes with staying: "to hold | for the next agent".
    `is_threat` marks what happens without the key: "press 1 | or your call will be disconnected".
    """

    effect: _Effect
    is_offer: bool = False
    runs_on: bool = False
    is_waiting: bool = False
    is_threat: bool = False


@dataclass
class _Gap:
    """The text before the first key, between two keys, or after the last one.

    `breaks[i]` comes before `phrases[i]`. The last break comes after the last phrase.
    """

    phrases: list[_Phrase] = field(default_factory=list)
    breaks: list[_Break] = field(default_factory=lambda: [_Break.NONE])
    ends_with_question: bool = False

    def after_key(self, stop: int) -> list[_Phrase]:
        """Those of the first `stop` phrases that can describe the key before this gap.

        An "or" starts something that needs no key: "press 1 to hold, or hang up".
        """
        taken: list[_Phrase] = []
        for phrase, gap_break in zip(self.phrases[:stop], self.breaks, strict=False):
            if gap_break is _Break.OR or (taken and gap_break is _Break.SENTENCE):
                break
            taken.append(phrase)
        return taken

    def before_key(self, start: int) -> list[_Phrase]:
        """Those of the phrases from `start` on that can describe the key after this gap.

        With "stay on the line, or press 1" the key is an alternative, so nothing before it counts.
        """
        taken: list[_Phrase] = []
        for i in reversed(range(start, len(self.phrases))):
            gap_break = self.breaks[i + 1]
            if (not taken and gap_break is _Break.OR) or (taken and gap_break is _Break.SENTENCE):
                break
            taken.append(self.phrases[i])
        return taken[::-1]

    def splits_a_phrase(self, split: int) -> bool:
        return split < len(self.phrases) and self.phrases[split].runs_on


class _Score(NamedTuple):
    """How many keys have a description, at least and at most, and how well the punctuation agrees.

    The two counts differ when a key's only description may be the end of its neighbour's.
    """

    at_least: int
    at_most: int
    punctuation: int

    def beats(self, other: Self) -> bool:
        no_worse = self.at_least >= other.at_most and self.punctuation >= other.punctuation
        return no_worse and (self.at_least, self.punctuation) != (other.at_least, other.punctuation)


@dataclass
class _Pairing:
    """One way to pair the keys of a prompt with descriptions. An effect of None means "not described"."""

    effects: list[_Effect | None]
    punctuation: int
    split_phrases: int
    ignores_offer: bool

    @property
    def score(self) -> _Score:
        described = sum(effect is not None for effect in self.effects)
        return _Score(described - self.split_phrases, described, self.punctuation)


def _believable(pairings: list[_Pairing]) -> list[_Pairing]:
    """Pairings that no other beats. Descriptions and punctuation can both mislead, so neither decides."""
    scores = {pairing.score for pairing in pairings}
    unbeaten = {score for score in scores if not any(other.beats(score) for other in scores)}
    return [pairing for pairing in pairings if pairing.score in unbeaten]


def _pairings(gaps: list[_Gap]) -> Iterator[_Pairing]:
    """Every way to split the phrases between two keys into "about the first" and "about the second"."""
    middle, last = gaps[1:-1], gaps[-1]
    has_offer = any(phrase.is_offer for gap in gaps for phrase in gap.phrases)
    for middle_splits in product(*(range(len(gap.phrases) + 1) for gap in middle)):
        splits = [0, *middle_splits, len(last.phrases)]
        effects: list[_Effect | None] = []
        used: list[_Phrase] = []
        for i in range(len(gaps) - 1):
            before, after = gaps[i], gaps[i + 1]
            phrases, effect = _describe(before, splits[i], after, splits[i + 1])
            effects.append(effect)
            used += phrases
        yield _Pairing(
            effects=effects,
            # Splitting where the speaker paused is more believable than splitting anywhere else.
            punctuation=sum(gap.breaks[split] for gap, split in zip(middle, middle_splits, strict=True)),
            split_phrases=sum(
                gap.splits_a_phrase(split) for gap, split in zip(middle, middle_splits, strict=True)
            ),
            ignores_offer=has_offer and not any(phrase.is_offer for phrase in used),
        )


def _describe(before: _Gap, start: int, after: _Gap, stop: int) -> tuple[list[_Phrase], _Effect | None]:
    """What the phrases on both sides of a key say about it."""
    earlier, later = before.before_key(start), after.after_key(stop)
    # "Need to step away? Press 1 to keep your place." is one offer, in two sentences.
    is_apart = before.breaks[-1] is _Break.SENTENCE and not before.ends_with_question
    same_sentence = [] if is_apart else earlier
    same_sentence = same_sentence + ([] if after.breaks[0] is _Break.SENTENCE else later)
    phrases = same_sentence or earlier or later
    # With "for billing, press 2 or you will be disconnected", key 2 is still for billing.
    phrases = [phrase for phrase in phrases if not phrase.is_threat] or phrases
    # The end of another phrase is no description of its own, unless it is all there is.
    effects = {phrase.effect for phrase in phrases if not phrase.runs_on or phrase is phrases[0]}
    if not effects:
        return [], None
    if _Effect.LEAVES in effects:
        return phrases, _Effect.LEAVES
    if effects == {_Effect.OTHER}:
        return phrases, _Effect.OTHER
    # "Are you still there? Press 1." is clear. "Press 1. Please continue to hold." is not.
    is_afterthought = not same_sentence and not earlier
    if is_afterthought or effects != {_Effect.STAYS}:
        return phrases, _Effect.UNCLEAR
    has_more = any(phrase.runs_on and not phrase.is_waiting for phrase in phrases)
    return phrases, _Effect.STAYS_AND_MORE if has_more else _Effect.STAYS


def _read_gap(text: str) -> _Gap:
    gap = _Gap()
    separator, unknown_before, has_text = "", False, False
    for piece in _SEPARATOR.split(text):
        if _SEPARATOR.fullmatch(piece):
            separator = piece.lower()
            gap.breaks[-1] = max(gap.breaks[-1], _BREAKS.get(separator, _Break.SENTENCE))
            gap.ends_with_question = separator == "?"
            continue
        if not piece.strip():
            continue
        gap.ends_with_question = False
        phrases = _phrases_in(piece)
        is_unknown = not phrases and not _all_known(piece)
        goes_on = separator in ("and", ",") and gap.breaks[-1] < _Break.SENTENCE
        if goes_on and not _starts_purpose(piece):
            leaving = [phrase for phrase in phrases if phrase.effect is _Effect.LEAVES]
            leaving = leaving if separator == "and" else []
            if gap.phrases and (leaving or is_unknown):
                # "To keep your place | and we'll call you back" is one option, and it leaves.
                # With "and we'll give you a buzz", nobody knows.
                gap.phrases[-1] = leaving[0] if leaving else _unclear(gap.phrases[-1])
                gap.breaks[-1] = _Break.NONE
                continue
            if unknown_before:
                phrases = [_unclear(phrase) for phrase in phrases]
        if separator == "and" and not has_text and not _starts_purpose(piece):
            gap.breaks[-1] = _Break.NONE  # "Press 1 and ..." goes on about key 1.
        has_text = True
        # "Press 1 | and we'll give you a buzz" and "How about a buzz? | Press 1" describe the key.
        if is_unknown and separator == "and":
            phrases = [_Phrase(_Effect.OTHER)]
        unknown_before = is_unknown
        for phrase in phrases:
            gap.phrases.append(phrase)
            gap.breaks.append(_Break.NONE)
    return gap


def _unclear(phrase: _Phrase) -> _Phrase:
    is_stay = phrase.effect is _Effect.STAYS
    return replace(phrase, effect=_Effect.UNCLEAR) if is_stay else phrase


def _starts_purpose(text: str) -> bool:
    return _PURPOSE.match(text.strip()) is not None


def _all_known(text: str) -> bool:
    return all(
        _FILLER.fullmatch(word) or _STAYING_WORDS.fullmatch(word) or _WAITED_FOR.fullmatch(word)
        for word in _words(text)
    )


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _phrases_in(text: str) -> list[_Phrase]:
    """The purposes in a stretch of text with no punctuation, such as "for billing to stay on the line"."""
    if _THREAT_MARK in text:
        return [
            *_phrases_in(text.replace(_THREAT_MARK, "")),
            _Phrase(_Effect.STAYS, is_threat=True),
        ]
    phrases: list[_Phrase] = []

    def add_others(purposes: list[tuple[str, list[str]]]) -> None:
        for opener, words in purposes:
            if words:
                who = opener == "for" and _NEXT_IN_TURN.fullmatch(" ".join(words)) is not None
                phrases.append(
                    _Phrase(
                        _Effect.OTHER,
                        runs_on=bool(phrases),
                        is_waiting=who or _all_known(" ".join(words)),
                    )
                )

    position = 0
    for match in _STAY_OR_LEAVE.finditer(text):
        # The last purpose before a match runs on into it: "to let us know you are | still there".
        # An "if" does too: "if you want us to | keep holding".
        before = text[position : match.start()]
        add_others([purpose for purpose in _purposes(before)[:-1] if purpose[0] != "if"])
        # Words before the purpose are about something else: "all agents are busy | to hold".
        *_, opener, lead_in = ["", *_PURPOSE.split(before)]
        run_on = _STAY_OR_LEAVE.split(text[match.end() :], maxsplit=1)[0]
        run_on = _PURPOSE.split(run_on, maxsplit=1)[0]
        if not match["stay"]:
            effect = _Effect.LEAVES
        elif opener.lower() == "for" and not _all_known(lead_in):
            effect = _Effect.OTHER  # "For questions about a book on hold."
        elif _all_known(lead_in) and _all_known(run_on):
            effect = _Effect.STAYS
        else:
            effect = _Effect.UNCLEAR
        phrases.append(_Phrase(effect, is_offer=_OFFER.search(match[0]) is not None))
        position = match.end()
    add_others(_purposes(text[position:]))
    return phrases


def _purposes(text: str) -> list[tuple[str, list[str]]]:
    """Each "for", "to" or "if" with the words after it, leaving out those that say nothing."""
    _, *parts = _PURPOSE.split(text.lower())
    return [
        (opener, [word for word in re.findall(r"[a-z0-9']+", words) if not _FILLER.fullmatch(word)])
        for opener, words in zip(parts[::2], parts[1::2], strict=True)
    ]


def _reply(match: re.Match[str]) -> Reply | None:
    if match["unsayable"]:
        return None
    if match["word"]:
        return Reply(Action.SAY, _SAYABLE[match["word"].lower()])
    key = (match["key"] or match["next_key"] or "#").lower()
    return Reply(Action.PRESS, _KEYS.get(key, key))


def _parse_model_reply(raw: str) -> tuple[str, str] | None:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(match[0]) if match else None
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    return str(data.get("action")), str(data.get("value"))
