"""What the words of a clip say about who is speaking.

These rules read a transcript and nothing else. Two kinds of text are easy to confuse: a recording that
opens like a person ("thank you for holding, please stay on the line") and a person who opens like a
recording ("thanks for holding, how can I help?"). Most of the rules exist to keep those apart.

Every function expects text that has been through `normalize`.
"""

import re


def normalize(transcript: str | None) -> str:
    """Collapse whitespace and use straight quotes, so one spelling of each pattern is enough."""
    text = (transcript or "").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return " ".join(text.split())


def any_of(*patterns: str) -> re.Pattern[str]:
    """One case-insensitive pattern that matches any of `patterns` as whole words."""
    return re.compile(rf"(?<!\w)(?:{'|'.join(patterns)})(?!\w)", re.IGNORECASE)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


# --- Recordings ---------------------------------------------------------------------------------------

_STAFF = r"(?:agent|representative|specialist|advisor|associate|operator|team member)s?"
_DIGIT = r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine)"

_RECORDED_CALL = r"calls? (?:is|are|may be|will be) (?:being )?(?:recorded|monitored)"

_QUEUE_MESSAGES = (
    r"your call is (?:very )?important",
    r"your call (?:will be|is being) answered",
    r"your call is (?:still )?in (?:the |a )?queue",
    r"in the order (?:it was |they were )?received",
    rf"all (?:of )?(?:our |the )?{_STAFF} are (?:currently |still )?(?:busy|assisting|helping)",
    r"experiencing (?:\w+ ){0,2}(?:high|heavy|long|higher|heavier|longer)",
    r"(?:estimated|approximate|expected) (?:wait|hold)",
    r"(?:short|brief) wait",
    r"(?:continue to|remain on|stay on) (?:hold|the line)",
    rf"next available {_STAFF}",
    rf"(?:{_STAFF}|someone) will be with you",
    r"will be with you shortly",
    r"(?:cannot|can't|unable to) offer (?:you )?(?:a )?callbacks?",
    _RECORDED_CALL,
    r"(?:quality|training) (?:purposes|assurance)",
    r"(?:menu|options) (?:has|have|may have) (?:recently )?changed",
)

# Words that no person on the line says, so they win over any friendly wording around them.
_MACHINE_ONLY = (
    r"(?:virtual|automated|digital) assistant",
    rf"press {_DIGIT}",
    r"para espa\w*",
)

# A voice bot pauses for an answer. Each pause is real silence, so its next line looks exactly like a
# person picking up, and audio classifiers often agree. Only the words give it away.
_VOICE_BOT = (
    r"did(?:n't| not) (?:quite )?catch that",
    r"not hearing you",
    r"say that again",
    r"background noise",
    r"(?:short|full|complete) sentences",
    r"tell me why you(?:'re| are) calling",
    r"direct you to the right",
    r"connect you to (?:our|the|a) team",
    r"this is an? (?:[\w-]+ )?emergency",
    r"hang up and dial",
)

# Speech recognizers trained on video subtitles produce these when given music or tones.
_RECOGNIZER_GHOSTS = (
    r"(?:thanks|thank you) for watching",
    r"see you (?:next time|in the next)",
    r"subscribe",
)

# Everyday words that recordings lean on and people also use. Too broad to overrule a classifier, so they
# only count when there is no verdict (see `could_be_recorded`).
_RECORDING_VOCABULARY = (
    r"thank you for (?:your )?patience",
    r"we (?:appreciate|value) your (?:patience|business|call)",
    r"we are (?:still )?(?:working|trying) to connect",
    r"while you wait",
    r"for faster service",
    r"did you know (?:you can|that)",
    r"(?:visit|go to) (?:our )?(?:website|app|www)",
    r"you (?:can|may) also (?:visit|reach|contact) us",
    r"customer service (?:\w+ )?(?:agent|representative|specialist|department|team|center|line|hours)",
    r"please (?:call|enter|dial|press|say|provide|hold|wait|try|visit|select|choose|listen|note)",
    r"enter your",
    r"call (?:the )?(?:number|us|back|again)",
    r"this number can (?:only )?be used",
    r"(?:number|option|selection) is (?:not valid|invalid)",
    r"(?:only|up to) \d+ (?:day|minute|hour|attempt)s? (?:is|are) (?:allowed|remaining|left|available)",
    r"(?:has|have) been (?:received|processed|submitted|updated|accepted|rejected|denied)",
    r"(?:information|request|application|return|refund|payment|balance|account)s?",
    r"if you (?:are|have|need|want|would like|know|do not)",
    r"to (?:speak|report|check|make|open|file|request|verify|confirm|review|access|update)",
    r"for (?:more )?(?:information|details|assistance|questions|help|options|inquiries)",
    r"you (?:will|may|can|should|must|need to) (?:receive|need|be|have|call|contact|provide)",
)

# --- People -------------------------------------------------------------------------------------------

_THANKS = r"(?:thanks|thank you) for (?:holding|waiting)"

_PERSONAL_QUESTIONS = (
    r"how (?:can|may) i (?:help|assist)",
    r"what can i (?:do|help)",
    r"who am i speaking",
    r"speaking with",
    r"my name is",
    r"are you (?:still )?there",
    r"can you hear me",
)

_LIVE_WORDING = (
    *_PERSONAL_QUESTIONS,
    _THANKS,
    r"how may i direct",
    r"how are you",
    r"what(?:'s| is) your name",
    r"can i (?:get|have) your",
    r"(?:may|can) i (?:speak|talk) (?:to|with)",
    r"who (?:am i|is this)",
    r"(?:am i|is this) (?:speaking|talking) (?:to|with)",
    r"thank you for calling.{0,20}(?:this is|i'm)",
    r"(?:hi|hello|hey),? (?:this is|i'm)",
    r"(?:hello|hi)\?",
    r"(?:anyone|somebody|someone) there",
    r"sorry (?:about|for) the (?:wait|hold|delay)",
    r"good (?:morning|afternoon|evening)",
)

_HAIL_MAX_WORDS = 6
_HAIL = (
    r"hello",
    r"are you (?:still )?there",
    r"(?:any|some)(?:one|body) (?:there|on the line)",
    r"can you hear me",
)

_queue_script = any_of(*_QUEUE_MESSAGES, *_MACHINE_ONLY, *_VOICE_BOT, *_RECOGNIZER_GHOSTS)
_machine_only = any_of(*_MACHINE_ONLY)
_recording_vocabulary = any_of(*_RECORDING_VOCABULARY)
# A recognizer often catches only the tail of a bot's line, so these accept fragments as well.
_voice_bot = any_of(
    *_MACHINE_ONLY,
    *_VOICE_BOT,
    _RECORDED_CALL,
    r"why you(?:'re| are) calling",
    r"direct you to",
    r"right (?:team|department)",
)
_personal = any_of(*_PERSONAL_QUESTIONS)
_live_wording = any_of(*_LIVE_WORDING)
_thanks = any_of(_THANKS, r"for holding")
_THANKS_WORDS = frozenset({"thank", "thanks", "you", "for", "holding", "waiting", "your", "the", "a"})
_greeting = any_of(
    r"how (?:can|may|might) (?:i|we) (?:help|assist)",
    r"my name is",
    r"who am i speaking (?:with|to)",
    r"this is \w+ speaking",
)
_time_of_day = any_of(r"good (?:morning|afternoon|evening)")
_recorded_greeting = any_of(
    r"(?:thanks|thank you) for calling",
    r"automated",
    r"call (?:you )?back",
    r"callbacks?",
    r"(?:office|business) hours",
    r"website",
    r"www",
)
_greeting_word = any_of(
    *_HAIL, _THANKS, r"hi", r"hey", r"how (?:can|may) i help", r"this is", r"speaking with"
)
_hail = any_of(*_HAIL)


def is_queue_script(text: str) -> bool:
    """A queue message, phone menu or voice bot, whatever the voice sounded like.

    Queue messages often open with "thank you for holding", as people do. A personal question or a name
    therefore outweighs the script wording, except for words only a machine says.
    """
    if _machine_only.search(text):
        return True
    return _queue_script.search(text) is not None and _personal.search(text) is None


def is_bare_thanks(text: str) -> bool:
    """Nothing but "thank you for holding", which on its own proves nothing.

    Some queues play it as a separate clip just after the music stops, where a person would start talking.
    """
    return _thanks.search(text) is not None and all(word in _THANKS_WORDS for word in _words(text))


def is_voice_bot(text: str) -> bool:
    """A voice bot or menu is talking, so its next few lines should not be trusted either."""
    return _voice_bot.search(text) is not None


def is_lyrics(text: str) -> bool:
    """The same phrase of three or more different words twice in a row: a jingle, not a person.

    A person who hears nothing back also repeats themselves ("Hello, can you hear me?"), so wording used to
    check the line does not count.
    """
    if _hail.search(text):
        return False
    words = _words(text)
    for size in range(3, len(words) // 2 + 1):
        for start in range(len(words) - 2 * size + 1):
            phrase = words[start : start + size]
            if len(set(phrase)) >= 3 and phrase == words[start + size : start + 2 * size]:
                return True
    return False


def is_greeting(text: str) -> bool:
    """A person opening the call: an offer to help, a name, or a "good morning" with no script around it."""
    if is_queue_script(text):
        return False
    if _greeting.search(text):
        return True
    return _time_of_day.search(text) is not None and _recorded_greeting.search(text) is None


def has_greeting_word(text: str) -> bool:
    """A weaker test than `is_greeting`, for short clips that already follow a silence."""
    return _greeting_word.search(text) is not None


def is_hail(text: str) -> bool:
    """A short "Hello?" or "Are you there?" from someone checking whether the line is alive."""
    if len(_words(text)) > _HAIL_MAX_WORDS or is_queue_script(text):
        return False
    return _hail.search(text) is not None


def could_be_recorded(text: str) -> bool:
    """The wording fits a recording. Deliberately broad: use it only when nothing has judged the audio."""
    return is_queue_script(text) or _recording_vocabulary.search(text) is not None


def has_live_wording(text: str) -> bool:
    """The wording fits a person talking to the caller. Recordings can match too."""
    return _live_wording.search(text) is not None
