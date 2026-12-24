import json
import re
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pickup_detector.prompts import Action, Reply, read_prompt, resolve_prompt


def answer(text, model_reply=None):
    reply = resolve_prompt(text, model_reply).reply
    return str(reply) if reply else None


def model_says(action, value):
    return json.dumps({"action": action, "value": value})


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("To remain on hold, press 3.", "press 3"),
        ("Press 4 so that you do not lose your place.", "press 4"),
        ("To avoid losing your place, press 1.", "press 1"),
        ("To give up your place, press 1. To keep your place, press 2.", "press 2"),
        ("If you would like to continue holding, please press one now.", "press 1"),
        ("If you are still there, press 1, otherwise your call will be disconnected.", "press 1"),
        ("Please press the number 2 key to keep waiting.", "press 2"),
        ("To stay in the queue, press or say 1.", "press 1"),
        ("To hold your place, press star.", "press *"),
        ("Press any key to stay on the line.", "press 1"),
        ("Say yes to continue holding.", "say yes"),
        ("Please say \u201cyeah\u201d if you are still waiting.", "say yes"),
        ("Say continue to continue holding.", "say continue"),
        ("Are you still there? Press 1.", "press 1"),
        ("Are you still there? Press 1 or say yes to continue.", "press 1"),
        ("Press 1 for sales. Press 2 for a callback. Press 3 to keep holding.", "press 3"),
        ("Press 1 for a callback or press 2 to remain on hold.", "press 2"),
        ("Press 1 for a callback and press 2 to remain on hold.", "press 2"),
        ("For a callback, press 1. To remain on hold, press 2.", "press 2"),
        ("For a callback. Press 1. To remain on hold. Press 2.", "press 2"),
        ("press 1 to keep holding press 2 for a callback", "press 1"),
        ("If you are still waiting, press 1 for sales, or press 2 to keep holding.", "press 2"),
        ("To get a callback, press 1. We will call you soon. To stay on the line, press 2.", "press 2"),
        ("To keep holding, press 1, for a callback, press 2.", "press 1"),
        ("For billing, press 2, or to keep holding, press 1.", "press 1"),
        ("Press 2 for billing, to continue holding press 1.", "press 1"),
        ("To remain on hold, press 1, for billing, press 2.", "press 1"),
        ("Press 1 to continue holding, or hang up and call back later.", "press 1"),
        ("Press 1 to continue holding. Otherwise, hang up and call back later.", "press 1"),
        ("Press 1 to keep holding. Press 2.", "press 1"),
        ("Press 1 to stay on the line for the next agent, or press 2 for a callback.", "press 1"),
        ("To get a callback, press 1. To stay on the line for the next agent, press 2.", "press 2"),
        ("To speak to sales, press 1. To keep holding, press 2.", "press 2"),
        ("press 1 to speak to sales press 2 to keep holding", "press 2"),
        ("Press 1 to let us know if you are still there.", "press 1"),
        ("Press 1 to let us know you are still there.", "press 1"),
        ("Please do not hang up. To keep holding, press 1.", "press 1"),
        ("We cannot offer a callback right now. To keep your place, press 1.", "press 1"),
    ],
)
def test_stay_options_are_taken(text, expected):
    assert answer(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Press 1 for a callback.",
        "Press 1 and we will call you back.",
        "To leave a voicemail, press 2.",
        "To leave us a message press 2.",
        "Press 9 to hang up.",
        "Press 1 to cancel.",
        "Press 1 to keep your place in line and we will call you when an agent is free.",
        "We can call you when it is your turn. To keep your place in line, press 1.",
        "If you no longer wish to hold, press 2.",
        "If you would rather not keep holding, press 1.",
        "To give up your place in line, press 1.",
        "Press 2 to lose your spot.",
    ],
)
@pytest.mark.parametrize("key", ["1", "2", "9"])
def test_leaving_options_are_refused_whatever_the_model_says(text, key):
    decision = resolve_prompt(text, model_says("press", key))
    assert decision.reply is None
    assert not decision.needs_model
    assert "leave the queue" in decision.reason


@pytest.mark.parametrize(
    "text",
    [
        "Press 1 to continue.",
        "For billing, press 2.",
        "Please stay on the line, or press 1.",
        "Please stay on the line, or press 2 for more options.",
        "To stay on the line, do nothing. Or press 1.",
        "Please continue to hold. Press 1 for billing.",
    ],
)
def test_other_keys_are_left_alone(text):
    decision = resolve_prompt(text, model_says("press", "1"))
    assert decision.reply is None
    assert decision.reason


@pytest.mark.parametrize(
    "text",
    [None, "", "x", "for holding.", "Please continue to hold.", "Hello, thanks for holding, how can I help?",
     "Or star to stay on the line", "Dial 9-1-1 to stay on the line", "Press 12 to stay on the line"],
)  # fmt: skip
def test_no_instruction_means_no_reply(text):
    decision = resolve_prompt(text, model_says("press", "1"))
    assert decision.reply is None
    assert decision.reason == ""


# The recording was cut off, so the phrase may describe either key.
UNCLEAR = "press 4 to keep your place press 5"


def test_an_unclear_prompt_sends_nothing_without_a_model():
    decision = read_prompt(UNCLEAR)
    assert decision.reply is None
    assert decision.needs_model
    assert decision.candidates == (Reply(Action.PRESS, "4"), Reply(Action.PRESS, "5"))


@pytest.mark.parametrize(
    "text",
    [
        "Press 1 for billing, to stay on the line. Press 2.",
        "Press 1 for billing to stay on the line, press 2.",
        "For billing press 1 to stay on the line, press 2.",
        "To leave a voicemail. Press 1 to stay on the line, press 2.",
        "Please continue to hold. Press 1 for billing. Press 2.",
        "To leave a voicemail. Press 1, to stay on the line. Press 2 to speak to sales press 3.",
        "Press 1 to speak to sales press 2 to stay on the line for billing press 3.",
        "Press 1 for sales for billing press 2 to stay on the line, press 3.",
    ],
)
def test_misleading_punctuation_is_unclear_too(text):
    decision = read_prompt(text)
    assert decision.reply is None
    assert decision.needs_model


def test_a_model_may_settle_an_unclear_prompt():
    assert answer(UNCLEAR, model_says("press", "4")) == "press 4"
    assert answer(UNCLEAR, "Sure: " + model_says("press", 4)) == "press 4"


def test_an_option_that_may_leave_is_not_a_candidate():
    decision = read_prompt("To leave a voicemail. Press 1 to stay on the line, press 2.")
    assert decision.candidates == (Reply(Action.PRESS, "2"),)


def test_a_prompt_with_too_many_readings_is_left_alone():
    text = " ".join(f"press {key} to keep holding for billing to keep holding" for key in "123456789" * 2)
    decision = resolve_prompt(text, model_says("press", "1"))
    assert decision.reply is None
    assert "too many" in decision.reason


@pytest.mark.parametrize(
    "model_reply",
    [
        model_says("press", "9"),
        model_says("say", "yes"),
        model_says("say", "4"),
        model_says("none", None),
        '{"action": "press"}',
        '{"action": ["press"], "value": {"4": 4}}',
        '["press", "4"]',
        "{not json}",
        "{" * 5000 + "}" * 5000,
        '{"a":' * 5000 + "1" + "}" * 5000,
        "press 4",
        "",
    ],
)
def test_any_other_model_answer_is_ignored(model_reply):
    assert resolve_prompt(UNCLEAR, model_reply) == read_prompt(UNCLEAR)


def test_a_model_cannot_change_a_clear_prompt():
    assert answer("Press 1 for sales or press 2 to keep holding.", model_says("press", "1")) == "press 2"


# Made-up recordings with the right answer. Most were written by someone who had not seen the code.
PROMPTS = [
    line.split("\t") for line in (Path(__file__).parent / "data" / "prompts.tsv").read_text().splitlines()
]


def test_no_recording_gets_a_wrong_answer():
    """Sending nothing is allowed here, because some wordings are too unusual to be sure about."""
    right = total = 0
    for expected, prompt in PROMPTS:
        for text in (prompt, re.sub(r"[.,;:?!]", "", prompt).lower()):
            given = answer(text) or "none"
            # "Say yes or press 1" takes either.
            takes_either = expected != "none" and given.startswith("say") and given in text.lower()
            assert given in (expected, "none") or takes_either, text
            right += given == expected
            total += 1
    assert right / total > 0.85


# --- Properties: whatever the prompt and whatever the model says ---

STAY = ["to stay on the line", "to keep your place", "to continue holding", "if you are still waiting"]
LEAVE = [
    "for a callback",
    "to have us call you back",
    "to leave a voicemail",
    "to leave a message",
    "to hang up",
    "if you no longer want to hold",
    "to give up your place",
]
OTHER = ["for billing", "to speak to sales", "for opening hours", "to hear this again"]
KEY_WORDS = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five"}
LAYOUTS = [
    "press {key} {purpose}",
    "{purpose} press {key}",
    "{purpose}, press {key}",
    "{purpose}. Press {key}",
]
JOINERS = [". ", ", ", " or ", ", or ", " and ", " "]

raw_answers = st.one_of(
    st.text(max_size=40),
    st.builds(
        model_says, st.sampled_from(["press", "say", "none"]), st.sampled_from([*"0123456789*#", "yes"])
    ),
)


@st.composite
def menus(draw):
    """A phone menu with distinct keys, and which of them stay in the queue and which leave it."""
    keys = draw(st.lists(st.sampled_from(sorted(KEY_WORDS)), min_size=1, max_size=4, unique=True))
    text, kinds = "", {}
    for key in keys:
        kinds[key] = draw(st.sampled_from(["stay", "leave", "other"]))
        purpose = draw(st.sampled_from({"stay": STAY, "leave": LEAVE, "other": OTHER}[kinds[key]]))
        spoken = draw(st.sampled_from([key, KEY_WORDS[key]]))
        option = draw(st.sampled_from(LAYOUTS)).format(key=spoken, purpose=purpose)
        text += (draw(st.sampled_from(JOINERS)) if text else "") + option
    return text, kinds


@given(menus())
def test_without_a_model_only_a_stay_option_is_ever_taken(menu):
    text, kinds = menu
    reply = read_prompt(text).reply
    assert reply is None or kinds[reply.value] == "stay"


@given(menus(), raw_answers)
def test_with_a_model_a_leaving_option_is_never_taken(menu, model_reply):
    text, kinds = menu
    reply = resolve_prompt(text, model_reply).reply
    assert reply is None or kinds[reply.value] != "leave"


VOCABULARY = [*STAY, *LEAVE, *OTHER, "press", "say", "enter", "the", "or", "and", "not", ",", ".", "?",
              "any key",
              "yes", "yeah", "continue", "star", *KEY_WORDS, *KEY_WORDS.values()]  # fmt: skip


@given(st.lists(st.sampled_from(VOCABULARY), max_size=25).map(" ".join), raw_answers)
def test_a_reply_is_always_something_the_prompt_said(text, model_reply):
    reply = resolve_prompt(text, model_reply).reply
    if reply is None:
        return
    names = {reply.value, KEY_WORDS.get(reply.value, reply.value)}
    names |= {"1": {"any key"}, "*": {"star"}, "yes": {"yeah"}}.get(reply.value, set())
    # "Press 1 for billing or 2 to keep holding" also asks for 2.
    verbs = ["press", "enter", "press the", "enter the", "or"] if reply.action is Action.PRESS else ["say"]
    assert any(f"{verb} {name}" in text for verb in verbs for name in names)


@given(st.text(), raw_answers)
def test_a_model_only_matters_when_the_prompt_is_unclear(text, model_reply):
    decision = read_prompt(text)
    if not decision.needs_model:
        assert resolve_prompt(text, model_reply) == decision
    assert resolve_prompt(text, model_reply).reply in (decision.reply, *decision.candidates)
