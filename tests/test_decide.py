import pytest

from pickup_detector import Clip, HeardClip, PickupDetector, Verdict
from pickup_detector.prompts import Action, Reply

LIVE, AUTOMATED, UNKNOWN = Verdict.LIVE, Verdict.AUTOMATED, Verdict.UNKNOWN

GREETING = "Hi, this is Robin, how can I help you?"
PLAIN = "One moment, let me look at that."
QUEUE = "Thank you for holding. Please stay on the line."


def heard(end, duration, transcript=None, verdict=UNKNOWN, silence=0.0, model_reply=None):
    return HeardClip(Clip(end - duration, end, silence), transcript, verdict, model_reply)


def judge(*clips):
    """Judge the clips of one call and return the last decision."""
    detector = PickupDetector()
    return [detector.judge(clip) for clip in clips][-1]


def picks_up(*clips):
    return judge(*clips).person


# --- One clip is enough ---


def test_a_greeting_the_classifier_calls_live():
    assert picks_up(heard(20, 2.4, GREETING, LIVE))


def test_a_short_greeting_waits():
    assert not picks_up(heard(20, 1.4, GREETING, LIVE))


@pytest.mark.parametrize("verdict", [LIVE, UNKNOWN])
def test_speech_after_silence(verdict):
    assert picks_up(heard(20, 2.4, PLAIN, verdict, silence=1.5))


def test_speech_after_silence_with_no_transcript():
    assert picks_up(heard(20, 2.4, None, UNKNOWN, silence=3))


def test_a_short_clip_after_silence_must_be_a_greeting():
    assert picks_up(heard(20, 1.2, "Can you hear me?", LIVE, silence=3))
    assert picks_up(heard(20, 1.2, "Thanks for holding, Sam", LIVE, silence=3))
    assert not picks_up(heard(20, 1.2, "So that is two.", LIVE, silence=3))


def test_less_than_1_5_s_of_quiet_is_not_a_silence():
    assert not picks_up(heard(20, 2.4, PLAIN, LIVE, silence=1.4))


def test_a_long_live_clip_after_a_long_hold():
    assert picks_up(heard(90, 3.0, PLAIN, LIVE))
    assert not picks_up(heard(89, 3.0, PLAIN, LIVE))
    assert not picks_up(heard(90, 2.9, PLAIN, LIVE))


# --- Two clips are needed ---


def test_two_live_clips_in_a_row():
    assert picks_up(heard(10, 2.0, PLAIN, LIVE), heard(60, 2.0, "It is on its way.", LIVE))


def test_a_recording_breaks_the_run():
    assert not picks_up(
        heard(10, 2.0, PLAIN, LIVE), heard(30, 4.0, QUEUE, AUTOMATED), heard(60, 2.0, PLAIN, LIVE)
    )


def test_short_fragments_do_not_count_towards_the_run():
    fragments = [heard(10 + 40 * i, 1.9, "So that is two.", LIVE) for i in range(4)]
    assert not picks_up(*fragments)


def test_a_second_line_soon_after_the_first_even_with_a_recording_between():
    first = heard(10, 1.4, "Yes, one second.", LIVE)
    assert picks_up(first, heard(20, 4.0, QUEUE, AUTOMATED), heard(40, 1.4, "There we are.", LIVE))
    assert not picks_up(first, heard(40.1, 1.4, "There we are.", LIVE))


def test_a_very_short_live_clip_does_not_start_a_conversation():
    assert not picks_up(heard(10, 1.1, "So that is two.", LIVE), heard(15, 1.4, "There we are.", LIVE))


# --- "Hello?" ---


def test_two_hellos_need_no_classifier():
    first = heard(100, 0.9, "Hello?")
    assert not picks_up(first)
    assert picks_up(first, heard(120, 0.9, "Hello?"))


def test_hellos_far_apart_are_a_looped_advert():
    clips = [heard(100 + 200 * i, 0.9, "Hello.", LIVE) for i in range(4)]
    assert not picks_up(*clips)


def test_slightly_longer_hellos_count_too():
    assert picks_up(heard(20, 1.3, "Hello?", LIVE), heard(30, 1.3, "Are you there?", LIVE))
    assert picks_up(heard(20, 1.3, "Hello?", UNKNOWN), heard(30, 1.3, "Are you there?", UNKNOWN))


def test_a_hello_right_after_a_live_line():
    assert picks_up(heard(10, 1.4, "Yes, one second.", LIVE), heard(35, 0.8, "Hello?"))


def test_a_hello_after_silence_needs_the_classifier():
    assert picks_up(heard(20, 0.9, "Hello?", LIVE, silence=3))
    assert not picks_up(heard(20, 0.9, "Hello?", UNKNOWN, silence=3))
    assert not picks_up(heard(20, 0.9, "Hello?", AUTOMATED, silence=3))


def test_a_person_repeating_themselves_is_not_a_jingle():
    assert picks_up(heard(100, 3.2, "Hello, can you hear me? Hello, can you hear me?", LIVE))


def test_other_very_short_clips_are_ignored():
    assert not picks_up(*[heard(10 * i, 0.9, "Bye.", LIVE, silence=5) for i in range(1, 6)])


# --- Recordings that sound or read like people ---


@pytest.mark.parametrize("silence", [0, 4])
@pytest.mark.parametrize("verdict", [LIVE, UNKNOWN])
@pytest.mark.parametrize(
    "text",
    [
        QUEUE,
        "Your call is important to us.",
        "Hi, I'm your virtual assistant. How can I help you today?",
        "Sorry, I didn't catch that.",
        "Bright all day, bright all day.",
        "Thank you for holding.",
        "Thanks for watching!",
    ],
)
def test_recordings_never_count_as_a_person(text, verdict, silence):
    clips = [heard(100 + 10 * i, 3.6, text, verdict, silence) for i in range(4)]
    assert not picks_up(*clips)


def test_a_person_after_a_bare_thank_you_is_still_caught():
    assert picks_up(
        heard(100, 1.5, "Thank you for holding.", LIVE, silence=2), heard(104, 2.4, GREETING, LIVE)
    )


def test_an_automated_verdict_is_trusted():
    assert not picks_up(*[heard(100 + 10 * i, 5, PLAIN, AUTOMATED, silence=4) for i in range(4)])


def test_after_a_voice_bot_only_a_greeting_counts():
    bot = heard(100, 4, "Tell me why you're calling.", AUTOMATED)
    assert not picks_up(bot, heard(110, 2.4, "Sorry, I did", LIVE, silence=6))
    assert not picks_up(bot, heard(110, 1.6, "I can do that", LIVE), heard(120, 1.6, "Sorry, I did", LIVE))
    assert picks_up(bot, heard(110, 2.4, GREETING, LIVE, silence=6))
    assert picks_up(bot, heard(146, 2.4, "Sorry, I did", LIVE, silence=6))


# --- No classifier verdict, no silence: words alone ---


def test_live_wording_after_a_minute_on_hold():
    assert picks_up(heard(60, 3.0, "Sorry about the wait, Robin here."))


@pytest.mark.parametrize(
    ("end", "duration", "text"),
    [
        (59, 3.0, GREETING),
        (60, 2.9, GREETING),
        (300, 6.0, "Hello! Did you know you can pay online?"),
        (300, 6.0, "New colours are in the shops all month."),
        (300, 3.4, ""),
        (89, 6.0, ""),
    ],
)
def test_words_alone_are_not_enough(end, duration, text):
    assert not picks_up(heard(end, duration, text))


def test_long_speech_after_a_long_hold_when_everything_else_failed():
    assert picks_up(heard(90, 3.5, None))


# --- Prompts ---


def test_a_stay_prompt_is_answered_and_never_a_person():
    decision = judge(heard(300, 4, "Hello, to stay on the line, press 1.", LIVE, silence=3))
    assert not decision.person
    assert decision.reply == Reply(Action.PRESS, "1")


def test_a_stay_prompt_breaks_a_run_of_live_clips():
    prompt = heard(30, 3, "Say yes if you are still waiting.", LIVE)
    assert not picks_up(heard(10, 2, PLAIN, LIVE), prompt, heard(60, 2, PLAIN, LIVE))


def test_a_repeated_prompt_is_answered_once():
    def prompt(end):
        return heard(end, 3, "To keep holding, press 1.", AUTOMATED)

    assert judge(prompt(100), prompt(145)).reply is None
    assert judge(prompt(100), prompt(146)).reply == Reply(Action.PRESS, "1")


def test_a_model_reply_is_used_only_within_the_prompt():
    text = "press 4 to keep your place press 5"
    assert judge(heard(9, 3, text, model_reply='{"action": "press", "value": "4"}')).reply
    assert judge(heard(9, 3, text, model_reply='{"action": "press", "value": "9"}')).reply is None


def test_a_refused_option_is_explained():
    decision = judge(heard(9, 3, "Press 1 for a callback.", AUTOMATED))
    assert decision.reply is None
    assert "leave the queue" in decision.reason


# --- State ---


def test_the_decision_stands_once_a_person_is_found():
    detector = PickupDetector()
    assert detector.judge(heard(20, 2.4, GREETING, LIVE)).person
    later = detector.judge(heard(30, 4, "To keep holding, press 1.", AUTOMATED))
    assert later.person
    assert later.reply is None


def test_detectors_do_not_share_state():
    PickupDetector().judge(heard(100, 0.9, "Hello?"))
    assert not picks_up(heard(105, 0.9, "Hello?"))
