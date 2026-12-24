# pickup-detector

A small Python library that listens to a phone line on hold and decides when a real person has picked up. It tells people apart from hold music, recorded announcements, phone menus and voice bots. It also decides how to answer prompts like "press 1 to stay on the line".

It does not place calls, connect to a phone system or notify anyone. You give it audio or transcripts, and it gives you decisions with reasons.

## Why this is hard

- Hold music with vocals sounds like speech. Voice detectors and audio classifiers both fall for it.
- Recordings and people use the same words. Both say "thank you for holding".
- Silence before speech is a good sign of a pickup, but voice bots pause too.
- There is little time. A person who hears nothing says "Hello?" once or twice and hangs up within seconds.

There are two ways to be wrong. A false alarm interrupts the user for a recording. A missed person costs the whole wait. The detector acts on one clip when the evidence is good. Otherwise it waits for one more.

## How it works

```mermaid
flowchart TD
    A[Phone audio] --> B[Label every 32 ms:<br>silence, music or speech]
    B --> C[Cut speech into clips]
    C --> D[Transcript]
    C --> E[Silence before the clip]
    C --> F[Audio classifier, optional:<br>live, automated or unknown]
    D --> G{Asks for a key or word<br>to stay in the queue?}
    G -- yes --> H[Send that key or word]
    G -- no --> I[Weigh words, silence and verdict<br>with what was heard just before]
    E --> I
    F --> I
    I --> J[Keep waiting]
    I --> K[A person is on the line]
```

The signals check each other:

- **Words** can overrule the classifier. A queue message, a jingle or a voice bot is never a person, even if it sounds live.
- **Silence, then speech** is what a pickup sounds like. One clip is enough, unless it is very short or a voice bot spoke moments before.
- **Speech straight after music** needs a "live" verdict and one more reason: a greeting, a second live clip, or a long time on hold.
- **"Hello?"** counts when it comes twice within 20 seconds, right after a live-sounding clip, or after a silence with a "live" verdict. Otherwise one is not enough, because adverts say hello too.
- **With no verdict**, because there is no classifier or it failed, the words, the silence and the time on hold decide.

| Module | What it does |
|---|---|
| `clips.py` | Turns labelled chunks into clips |
| `rules.py` | Reads a transcript: queue message, voice bot, greeting, "Hello?", jingle |
| `prompts.py` | Answers stay-in-queue prompts |
| `decide.py` | `PickupDetector`, which weighs everything and keeps the state of the call |
| `classifier.py` | Interface for an audio classifier, and an adapter for OpenAI-compatible chat endpoints |
| `audio.py` | Silero VAD and Whisper, for recordings (optional) |

`PickupDetector` does no I/O and has no clock. Time comes in with each clip, so a call can be replayed exactly.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or later.

```console
$ git clone https://github.com/alanlekah/pickup-detector
$ cd pickup-detector
$ uv sync
$ uv run pickup-detector replay examples/long_hold.jsonl
```

The example is an invented call. The classifier wrongly says "live" for four recordings before a person picks up:

```text
 0:09.8  wait     classifier heard a recording
                  "Thank you for calling Acme Internet. All of our agents are busy at the moment." (classifier: automated)
 1:09.0  wait     words of a queue message or voice bot
                  "Thank you for holding. Please stay on the line for the next available agent." (classifier: live)
 1:43.9  wait     repeated line, as in a jingle
                  "Faster than ever, faster than ever." (classifier: live)
 2:13.3  wait     only a thank-you for holding, which recordings say too
                  "Thank you for holding." (classifier: live)
 2:18.2  wait     classifier heard a recording
                  "Your call will be answered in the order it was received." (classifier: automated)
 2:51.9  wait     one hello is not enough, listening for another
                  "Hello." (classifier: live)
 3:29.3  wait     words of a queue message or voice bot
                  "Thank you for holding. Please stay on the line for the next available agent." (classifier: unknown)
 4:10.1  PERSON   a person's greeting, classifier says live
                  "Hi, thanks for holding, this is Robin. How can I help you?" (classifier: live)
```

`examples/` has two more. In `hello_twice.jsonl` the person only ever says "Hello?". In `stay_prompt.jsonl` a menu asks for a key to stay in the queue.

### From Python

```python
from pickup_detector import Clip, HeardClip, PickupDetector

detector = PickupDetector()
for start in (118.3, 123.6):
    heard = HeardClip(Clip(start_s=start, end_s=start + 0.9), transcript="Hello?")
    print(detector.judge(heard))
```

```text
Decision(person=False, reason='one hello is not enough, listening for another', reply=None)
Decision(person=True, reason='someone checking the line for the second time', reply=None)
```

On a live call, pass a label for every 32 ms of audio to `ClipBuilder.add`. It returns a clip when one ends. Transcribe that stretch of audio, classify it if you can, and give the result to the detector.

### From a recording

```console
$ uv sync --extra audio
$ uv run pickup-detector listen call.wav
```

This prints the same kind of timeline. The extra installs PyTorch, so it is large, and the first run downloads a Whisper model. After that everything runs on your machine.

To add an audio classifier, point it at a chat endpoint that follows the OpenAI format and accepts audio. This sends every clip of the call to that endpoint.

```console
$ export PICKUP_BASE_URL=https://api.example.com/v1
$ export PICKUP_MODEL=name-of-an-audio-model
$ export PICKUP_API_KEY=your-key
$ uv run pickup-detector listen call.wav --classifier
```

If the endpoint fails, is slow or answers anything but "live" or "automated", the verdict is "unknown". It is never a guess.

### Clip files

`replay` reads one JSON object per line:

| Field | Meaning |
|---|---|
| `start`, `end` | Seconds since listening began. The end includes the pause that closed the clip, about half a second. |
| `silence_before` | Seconds of silence before the clip. Default 0. |
| `transcript` | What was said. |
| `verdict` | `live`, `automated` or `unknown`. Default `unknown`. |
| `model_reply` | A language model's raw answer about an unclear prompt, if one was asked. |

## Prompt safety

Some queues ask "press 1 to stay on the line" and drop callers who do not answer. The wrong key can also lose the place, so the rule is strict: **a key or word is sent only if the prompt itself ties it to staying in the queue.** Callback, voicemail and hang-up options are never chosen.

The words decide first. The code tries every way to pair the keys in the prompt with the descriptions around them. It answers only if every believable pairing agrees.

There are endless ways to offer a callback ("hold your place and we'll give you a buzz"), so a list of them is never complete. A description only counts as "stay" when all of its words are known to go with staying. One unknown word makes the prompt unclear.

A language model may help when a prompt is unclear. It does not get to write the answer. The code lists the options that could mean "stay", and the model can only pick one of those. It cannot add a key or word that the prompt did not say, and it cannot pick an option that is known to leave the queue. A model that is wrong, confused or misled by something said on the line can at worst pick another option from that short list, or none.

Property-based tests check this with generated menus and arbitrary model answers. Another test runs 1,050 made-up recordings, most of them written without seeing the code, and allows no wrong answer. Real recordings can still find a gap, and on an unclear prompt a model can still pick a wrong option from the list.

## Limits

- English only.
- The word lists and time limits were tuned by hand on phone audio. Other lines will need their own tuning.
- No accuracy numbers are claimed. There is no labelled test set here, and every example is invented.
- Without a classifier it is much weaker. An unfamiliar recording after a silence counts as a person, and a person heard in the first minute with no silence before them is missed until they pause or say "Hello?" twice.
- It depends on the transcript. If speech recognition mishears a key, the wrong key can be sent.
- The built-in labels call the first second and a half after speech "silence", even over music. An announcement mixed over loud music may therefore be cut into several clips.
- `listen` works on files. It is a way to try the detector, not a phone integration.
- Laws on recording and monitoring calls differ by country and state. Some require everyone on the call to agree. Check the ones that apply to you.

## Development

```console
$ uv run pytest -q
$ uvx ruff check .
```

The tests need no network and no models. The Silero and Whisper calls themselves are not covered by them.

## License

MIT
