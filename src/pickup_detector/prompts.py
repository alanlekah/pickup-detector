"""Decides how to answer "press 1 to stay on the line".

The wrong key is worse than no key, because it can give up a place in the queue. A reply is only sent when
the words of the prompt tie a key, or a word to say, to staying in the queue. Options that leave the queue
(callback, voicemail, hanging up) are never taken.

The hard part is telling which words describe which key. Menus say "press 1 to hold" or "to hold, press 1",
mix the two, and speech recognizers drop or misplace the punctuation. So every way to pair keys with
descriptions is tried. A key is pressed only if it means "stay" in every believable pairing.

A language model may help with one thing: when the pairings disagree, it may choose between the candidates
found here. The candidates come from the prompt alone, so nothing the model says can add a key, a
word or an option that leaves the queue.
"""

import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum, IntEnum, StrEnum
from itertools import product
from typing import NamedTuple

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
}
_SAYABLE = {"yes": "yes", "yeah": "yes", "continue": "continue"}

_INSTRUCTION = any_of(
    r"(?:press|enter|dial|hit|punch|push)(?:t?ing)? (?:or say )?(?:the )?(?:number |digit )?"
    # Not the first digit of a longer number, as in "dial 9-1-1".
    rf"(?P<key>[0-9*#](?![ -]?\d)|{'|'.join(_KEYS)})(?: (?:key|button|sign))?",
    rf"(?:say|speak) \"?(?P<word>{'|'.join(_SAYABLE)})\"?",
)

_STAY = any_of(
    r"(?:remain|stay)(?:ing)? (?:on|in) (?:the )?(?:line|hold|queue)",
    r"(?:continue|keep) (?:to )?(?:hold|wait)(?:ing)?",
    r"(?:on |(?<=to ))hold",
    r"your (?:place|spot)",
    r"(?:keep|hold)(?:ing)? (?:your )?(?:place|spot|call)",
    r"keep you in (?:the )?(?:queue|line)",
    r"still (?:there|holding|waiting)",
)
_CALLBACK_WORDING = (
    r"call-?backs?",
    r"a call back",
    r"(?:call|phone|ring|text|contact|reach|notify)(?:ing)? you",
    r"(?:get|receive|request|schedule|return)(?:ing)? (?:a |your |the )?(?:return |phone )?call",
)
_CALLBACK = any_of(*_CALLBACK_WORDING)
_LEAVE = any_of(
    *_CALLBACK_WORDING,
    r"call(?:ing)? (?:me |us )?back",
    r"voice ?mail(?:box)?",
    r"leave (?:us )?(?:a |the |your )?(?:message|name|number)",
    r"hang(?:ing)? ?up",
    r"disconnect(?:ing)?",
    r"end (?:this|the|your) call",
    r"opt(?:ing)? out",
    r"cancel",
    r"(?:leave|exit) (?:the|this) (?:queue|line)",
    r"(?<!not )(?<!n't )(?<!never )(?<!avoid )(?<!without )"
    r"(?:los(?:e|ing)|giv(?:e|ing) up|forfeit(?:ing)?) (?:your |the )?(?:place|spot)",
    r"another time",
    r"(?:call|try) (?:us )?(?:again|later)",
    r"(?:no longer|not|cannot|\w+n't|stop|without|instead of|rather than) (?:\w+ ){0,3}?"
    r"(?:hold|wait|stay|remain|keep)(?:ing)?",
)
# These contain the words of a leaving option but do not offer one.
_NOT_LEAVING = any_of(
    r"(?:do not|don't|never) (?:hang up|disconnect)",
    r"(?:cannot|can't|unable to|not able to) offer (?:you )?(?:a |any )?(?:call ?backs?|voice ?mail)",
)
# Neither a purpose nor a hint of one, although it has "for" in it.
_THANKS = any_of(r"(?:thank you|thanks) for \w+")
_IGNORED = re.compile(f"{_NOT_LEAVING.pattern}|{_THANKS.pattern}", re.IGNORECASE)

_STAY_OR_LEAVE = re.compile(f"(?P<leave>{_LEAVE.pattern})|(?P<stay>{_STAY.pattern})", re.IGNORECASE)
# "Want to" goes on with a purpose instead of starting one.
_PURPOSE = re.compile(r"\b(for|if|(?<!want )(?<!like )(?<!wish )to)\b", re.IGNORECASE)
_FILLER = re.compile(
    r"(?:a|also|an|and|any|at|button|continue|just|key|keypad|know|let|now|on|or|otherwise|phone|please|"
    r"simply|so|telephone|the|then|time|to|us|your)"
)
_SEPARATOR = re.compile(r"([.;?!]|,|\band\b|\bor\b)", re.IGNORECASE)

_MAX_PAIRINGS = 5000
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
    text = _IGNORED.sub(" ", normalize(transcript))
    found = list(_INSTRUCTION.finditer(text))
    if not found:
        return PromptDecision(None, "")
    replies = [_reply(match) for match in found]
    starts = [0, *(match.end() for match in found)]
    ends = [*(match.start() for match in found), len(text)]
    gaps = [_read_gap(text[start:end]) for start, end in zip(starts, ends, strict=True)]
    if math.prod(len(gap.phrases) + 1 for gap in gaps[1:-1]) > _MAX_PAIRINGS:
        return PromptDecision(None, "too many options to tell apart, nothing sent")

    pairings = list(_pairings(gaps))
    believable = _believable(pairings)
    # "We can call you when it is your turn. To keep your place in line, press 1." That key is a callback.
    if any(pairing.ignores_callback for pairing in believable):
        return PromptDecision(None, _LEAVES)

    def replies_that(effect: _Effect, pairing: _Pairing) -> set[Reply]:
        return {reply for reply, found in zip(replies, pairing.effects, strict=True) if found is effect}

    sure = set.intersection(*(replies_that(_Effect.STAYS, pairing) for pairing in believable))
    sure -= set().union(*(replies_that(_Effect.LEAVES, pairing) for pairing in believable))
    for reply in replies:
        if reply in sure:
            return PromptDecision(reply, "the prompt asks for this to stay in the queue")

    # A candidate stays in some believable pairing and leaves in none at all, believable or not.
    leaving = set().union(*(replies_that(_Effect.LEAVES, pairing) for pairing in pairings))
    hopeful = set().union(
        *(replies_that(effect, p) for p in believable for effect in (_Effect.STAYS, _Effect.UNCLEAR))
    )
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


class _Effect(Enum):
    """What pressing a key does, or what a phrase says it does."""

    STAYS = "stays"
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
    """`runs_on` marks one that may only be the end of the phrase before it: "to speak | to sales"."""

    effect: _Effect
    is_callback: bool = False
    runs_on: bool = False


@dataclass
class _Gap:
    """The text before the first key, between two keys, or after the last one.

    `breaks[i]` comes before `phrases[i]`. The last break comes after the last phrase.
    """

    phrases: list[_Phrase] = field(default_factory=list)
    breaks: list[_Break] = field(default_factory=lambda: [_Break.NONE])

    def after_key(self, stop: int) -> list[_Phrase]:
        """Those of the first `stop` phrases that can describe the key before this gap.

        An "or" starts something that needs no key: "press 1 to hold, or hang up".
        """
        taken: list[_Phrase] = []
        for phrase, gap_break in zip(self.phrases[:stop], self.breaks, strict=False):
            if gap_break is _Break.OR or (taken and gap_break is _Break.SENTENCE):
                break
            if not phrase.runs_on:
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
            if i == start or not self.phrases[i].runs_on:
                taken.append(self.phrases[i])
        return taken

    def splits_a_phrase(self, split: int) -> bool:
        return split < len(self.phrases) and self.phrases[split].runs_on


class _Score(NamedTuple):
    """How many keys have a description, at least and at most, and how well the punctuation agrees.

    The two counts differ when a key's only description may be the end of its neighbour's.
    """

    at_least: int
    at_most: int
    punctuation: int

    def beats(self, other: "_Score") -> bool:
        no_worse = self.at_least >= other.at_most and self.punctuation >= other.punctuation
        return no_worse and (self.at_least, self.punctuation) != (other.at_least, other.punctuation)


@dataclass
class _Pairing:
    """One way to pair the keys of a prompt with descriptions. An effect of None means "not described"."""

    effects: list[_Effect | None]
    punctuation: int
    split_phrases: int
    ignores_callback: bool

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
    has_callback = any(phrase.is_callback for gap in gaps for phrase in gap.phrases)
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
            ignores_callback=has_callback and not any(phrase.is_callback for phrase in used),
        )


def _describe(before: _Gap, start: int, after: _Gap, stop: int) -> tuple[list[_Phrase], _Effect | None]:
    """What the phrases on both sides of a key say about it."""
    earlier, later = before.before_key(start), after.after_key(stop)
    same_sentence = [] if before.breaks[-1] is _Break.SENTENCE else earlier
    same_sentence = same_sentence + ([] if after.breaks[0] is _Break.SENTENCE else later)
    phrases = same_sentence or earlier or later
    effects = {phrase.effect for phrase in phrases}
    if not effects:
        return [], None
    if _Effect.LEAVES in effects:
        return phrases, _Effect.LEAVES
    if _Effect.STAYS not in effects:
        return phrases, _Effect.OTHER
    # "Are you still there? Press 1." is clear. "Press 1. Please continue to hold." is not.
    is_afterthought = not same_sentence and not earlier
    is_clear = effects == {_Effect.STAYS} and not is_afterthought
    return phrases, _Effect.STAYS if is_clear else _Effect.UNCLEAR


def _read_gap(text: str) -> _Gap:
    gap = _Gap()
    for piece in _SEPARATOR.split(text):
        if _SEPARATOR.fullmatch(piece):
            gap.breaks[-1] = max(gap.breaks[-1], _BREAKS.get(piece.lower(), _Break.SENTENCE))
            continue
        for phrase in _phrases_in(piece):
            gap.phrases.append(phrase)
            gap.breaks.append(_Break.NONE)
    return gap


def _phrases_in(text: str) -> list[_Phrase]:
    """The purposes in a stretch of text with no punctuation, such as "for billing to stay on the line"."""
    phrases: list[_Phrase] = []

    def add_others(purposes: list[tuple[str, list[str]]]) -> None:
        for _, words in purposes:
            if words:
                phrases.append(_Phrase(_Effect.OTHER, runs_on=bool(phrases)))

    position = 0
    for match in _STAY_OR_LEAVE.finditer(text):
        # The last purpose before a match runs on into it: "to let us know you are | still there".
        # An "if" does too: "if you want us to | keep holding".
        earlier = _purposes(text[position : match.start()])[:-1]
        add_others([purpose for purpose in earlier if purpose[0] != "if"])
        effect = _Effect.STAYS if match["stay"] else _Effect.LEAVES
        phrases.append(_Phrase(effect, is_callback=_CALLBACK.search(match[0]) is not None))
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


def _reply(match: re.Match[str]) -> Reply:
    if match["word"]:
        return Reply(Action.SAY, _SAYABLE[match["word"].lower()])
    key = match["key"].lower()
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
