import re

import pytest

from pickup_detector import rules
from pickup_detector.rules import (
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

QUEUE_SCRIPTS = [
    "Your call is important to us.",
    "Your call will be answered by the next free agent.",
    "Your call is still in the queue.",
    "Calls are taken in the order they were received.",
    "All of our representatives are currently busy.",
    "We are experiencing a higher than usual number of calls.",
    "The estimated wait time is ten minutes.",
    "There is a brief wait.",
    "Please continue to hold.",
    "Thank you for holding, please stay on the line.",
    "The next available team member will take your call.",
    "One of our advisors will be with you soon.",
    "Someone from the team, will be with you shortly.",
    "We cannot offer a callback today.",
    "This call may be recorded.",
    "For training purposes we keep a copy.",
    "Listen closely, our options have recently changed.",
    "This is the automated assistant.",
    "Press 4 for billing.",
    "Para español, oprima nueve.",
]
VOICE_BOT_LINES = [
    "Sorry, I didn't catch that.",
    "I'm not hearing you very well.",
    "Could you say that again?",
    "There may be some background noise.",
    "Try to answer in short sentences.",
    "In a few words, tell me why you're calling.",
    "Then I can direct you to the right place.",
    "Okay, I will connect you to our team.",
    "If this is a life-threatening emergency, hang up.",
    "For urgent repairs, hang up and dial the night line.",
]
RECOGNIZER_GHOSTS = ["Thanks for watching!", "See you in the next one.", "Like and subscribe"]
RECORDING_VOCABULARY = [
    "Thank you for your patience.",
    "We value your business.",
    "We are still trying to connect you.",
    "Try our app while you wait.",
    "For faster service, have your card ready.",
    "Did you know you can pay online?",
    "Visit our website.",
    "You can also reach us by post.",
    "Our customer service team is here for you.",
    "Please listen to the following options.",
    "Enter your card number.",
    "Do call us tomorrow.",
    "This number can only be used once.",
    "That selection is invalid.",
    "Only 2 attempts are remaining.",
    "The form has been submitted.",
    "Your refunds are on the way.",
    "If you would like a new card",
    "to report a fault",
    "for more details",
    "You will need a reference.",
]
LIVE_WORDING = [
    "How may I assist?",
    "What can I do for you?",
    "Who am I speaking with?",
    "You're speaking with Robin.",
    "My name is Robin.",
    "Are you still there?",
    "Can you hear me?",
    "Thanks for waiting.",
    "How may I direct you?",
    "How are you today?",
    "What's your name?",
    "Can I get your postcode?",
    "May I speak to the policy holder?",
    "Who is this?",
    "Is this talking to Sam?",
    "Am I speaking with Sam?",
    "Thank you for calling Acme, this is Robin.",
    "Hey, I'm Robin.",
    "Hello?",
    "Is somebody there?",
    "Sorry about the delay.",
    "Good evening.",
]


@pytest.mark.parametrize(
    ("patterns", "examples"),
    [
        (rules._QUEUE_MESSAGES + rules._MACHINE_ONLY, QUEUE_SCRIPTS),
        (rules._VOICE_BOT, VOICE_BOT_LINES),
        (rules._RECOGNIZER_GHOSTS, RECOGNIZER_GHOSTS),
        (rules._RECORDING_VOCABULARY, RECORDING_VOCABULARY),
        (rules._LIVE_WORDING, LIVE_WORDING),
    ],
)
def test_every_pattern_has_an_example(patterns, examples):
    unused = [p for p in patterns if not any(rules.any_of(p).search(text) for text in examples)]
    assert unused == []


@pytest.mark.parametrize("text", QUEUE_SCRIPTS + VOICE_BOT_LINES + RECOGNIZER_GHOSTS)
def test_scripts_are_recognised_and_are_neither_greeting_nor_hail(text):
    assert is_queue_script(text)
    assert could_be_recorded(text)
    assert not is_greeting(text)
    assert not is_hail(text)


@pytest.mark.parametrize("text", RECORDING_VOCABULARY)
def test_recording_vocabulary_is_only_a_hint(text):
    assert could_be_recorded(text)
    assert not is_queue_script(text)


@pytest.mark.parametrize("text", LIVE_WORDING)
def test_live_wording(text):
    assert has_live_wording(text)
    assert not is_queue_script(text)


@pytest.mark.parametrize(
    "text",
    [
        "Thanks for the brief wait, how can I help?",
        "Hi, my name is Robin, this call may be recorded.",
        "Are you still there? Please stay on the line.",
    ],
)
def test_a_personal_question_or_name_outweighs_script_words(text):
    assert not is_queue_script(text)


@pytest.mark.parametrize(
    "text",
    [
        "Hi, I'm your virtual assistant. How can I help you today?",
        "Are you still there? Press 1.",
        "How can I help? Para español, oprima dos.",
    ],
)
def test_machine_only_words_outweigh_a_personal_question(text):
    assert is_queue_script(text)
    assert not is_greeting(text)


@pytest.mark.parametrize("text", ["", "What is the reference on your letter?", "One moment, let me look."])
def test_plain_speech_matches_nothing(text):
    for rule in (
        is_queue_script,
        is_bare_thanks,
        is_voice_bot,
        is_lyrics,
        is_greeting,
        is_hail,
        has_greeting_word,
        could_be_recorded,
        has_live_wording,
    ):
        assert not rule(text), rule.__name__


@pytest.mark.parametrize("text", ["Thank you for holding.", "thanks for waiting", "for holding."])
def test_bare_thanks(text):
    assert is_bare_thanks(text)


@pytest.mark.parametrize(
    "text", ["Thank you for holding, this is Robin.", "Thank you.", "Hi, thanks for holding"]
)
def test_thanks_with_anything_else_is_not_bare(text):
    assert not is_bare_thanks(text)


@pytest.mark.parametrize("text", [*VOICE_BOT_LINES, "and direct you to", "right department.", "Press 2"])
def test_voice_bot_lines_and_fragments(text):
    assert is_voice_bot(text)


def test_a_person_is_not_a_voice_bot():
    assert not is_voice_bot("Good afternoon, this is Robin, how may I assist you?")


@pytest.mark.parametrize(
    "text",
    ["Bright all day, bright all day.", "Oh faster than ever, faster than ever, faster than ever"],
)
def test_lyrics(text):
    assert is_lyrics(text)


@pytest.mark.parametrize(
    "text",
    [
        "Hello, hello, hello, hello.",
        "Hello, can you hear me? Hello, can you hear me?",
        "Are you there? Are you there?",
        "Yes. Yes. Yes. Yes. Yes. Yes.",
        "This is Robin. How can I help you today?",
    ],
)
def test_repetition_by_a_person_is_not_lyrics(text):
    assert not is_lyrics(text)


@pytest.mark.parametrize(
    "text",
    [
        "Good morning, Acme Internet.",
        "Good afternoon, this is Robin at the service desk.",
        "Thank you for calling Acme Internet, how may I help you?",
        "How can we help?",
        "Hi, my name is Robin.",
        "This is Robin speaking.",
        "Who am I speaking with?",
    ],
)
def test_greetings(text):
    assert is_greeting(text)


@pytest.mark.parametrize(
    "text",
    [
        "Thank you for holding.",
        "Good morning, thank you for calling Acme Internet.",
        "Good evening. Our office hours are nine to five.",
        "Good evening. You can find us on our website.",
        "Good afternoon. We will call you back.",
        "Good afternoon, you have reached the automated line.",
        "This is a message for all customers.",
    ],
)
def test_recorded_openings_are_not_greetings(text):
    assert not is_greeting(text)


@pytest.mark.parametrize(
    "text",
    ["Hello?", "Hello, hello?", "Hello, are you there?", "Are you still there?", "Is anyone there?",
     "Somebody on the line?", "Hello, can you hear me?"],
)  # fmt: skip
def test_hails(text):
    assert is_hail(text)
    assert has_greeting_word(text)


@pytest.mark.parametrize(
    "text",
    ["", "Bye.", "Hi", "Thank you.", "team member.", "Hello, please continue to hold",
     "Hello and welcome to Acme Internet, the home of fast"],
)  # fmt: skip
def test_other_short_clips_are_not_hails(text):
    assert not is_hail(text)


@pytest.mark.parametrize("text", ["Hey there", "Thanks for holding", "Hi, this is Robin"])
def test_greeting_words(text):
    assert has_greeting_word(text)


def test_words_are_matched_whole():
    assert not has_greeting_word("Which one is it")
    assert not rules.any_of(r"press \d+").search("express 12")


def test_normalize():
    assert normalize(None) == ""
    assert normalize("  what\u2019s \n your\tname ") == "what's your name"
    assert is_voice_bot(normalize("Sorry, I didn\u2019t catch that."))


def test_any_of_ignores_case_and_returns_a_pattern():
    assert isinstance(rules.any_of("a"), re.Pattern)
    assert is_hail("HELLO?")
