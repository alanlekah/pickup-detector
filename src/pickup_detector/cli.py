"""Command line: replay a file of clips, or listen to a recording, and print what was decided and why."""

import argparse
import json
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

from . import audio
from .classifier import ChatModel
from .clips import Clip
from .decide import HeardClip, PickupDetector, Verdict
from .rules import normalize


class BadInput(Exception):
    """The input cannot be used. The message says why, for the person at the terminal."""


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        _print_timeline(args.clips(args))
    except (BadInput, audio.MissingAudioExtra) as error:
        print(f"pickup-detector: {error}", file=sys.stderr)
        return 2
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pickup-detector", description="Decide when a real person has picked up a phone line on hold."
    )
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    replay = commands.add_parser("replay", help="judge clips from a JSONL file")
    replay.add_argument("file", type=Path, help="one JSON object per line: start, end, transcript, ...")
    replay.set_defaults(clips=lambda args: _clips_from_file(args.file))

    listen = commands.add_parser("listen", help="judge a recording (needs the audio extra)")
    listen.add_argument("file", type=Path, help="a WAV file")
    listen.add_argument(
        "--whisper-model", default="base.en", help="downloaded on first use (default: %(default)s)"
    )
    listen.add_argument(
        "--classifier",
        action="store_true",
        help="send each clip to the chat endpoint set in PICKUP_BASE_URL, PICKUP_MODEL and PICKUP_API_KEY",
    )
    listen.set_defaults(clips=_clips_from_audio)
    return parser


def _clips_from_audio(args: argparse.Namespace) -> Iterator[HeardClip]:
    try:
        chat = ChatModel() if args.classifier else None
    except ValueError as error:
        raise BadInput(f"{error}. Set PICKUP_BASE_URL and PICKUP_MODEL.") from error
    try:
        samples = audio.load_audio(str(args.file))
    except (OSError, ValueError) as error:
        raise BadInput(f"cannot read {args.file}: {error}") from error
    except IndexError as error:
        # The decoder looks for the first audio stream without checking that there is one.
        raise BadInput(f"{args.file} holds no audio") from error
    label = audio.ChunkLabeller(audio.silero_speech_probability())
    return audio.hear(samples, label, audio.whisper_transcriber(args.whisper_model), chat)


def _clips_from_file(path: Path) -> Iterator[HeardClip]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise BadInput(f"cannot read {path}: {error}") from error
    previous_end = 0.0
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            heard = _parse_clip(line)
            if not previous_end <= heard.clip.start_s < heard.clip.end_s:
                raise ValueError("clips must be in time order and end after they start")
        except (ValueError, TypeError, KeyError) as error:
            problem = f"missing field {error}" if isinstance(error, KeyError) else error
            raise BadInput(f"{path}, line {number}: {problem}") from error
        previous_end = heard.clip.end_s
        yield heard


def _parse_clip(line: str) -> HeardClip:
    fields = json.loads(line)
    if not isinstance(fields, dict):
        raise ValueError("expected a JSON object")
    for name in ("transcript", "model_reply"):
        if not isinstance(fields.get(name), str | None):
            raise ValueError(f"{name} must be text")
    return HeardClip(
        clip=Clip(float(fields["start"]), float(fields["end"]), float(fields.get("silence_before", 0.0))),
        transcript=fields.get("transcript"),
        verdict=Verdict(fields.get("verdict", "unknown")),
        model_reply=fields.get("model_reply"),
    )


def _print_timeline(clips: Iterable[HeardClip]) -> None:
    detector = PickupDetector()
    for heard in clips:
        decision = detector.judge(heard)
        action = "PERSON" if decision.person else str(decision.reply or "wait")
        print(f"{_clock(heard.clip.end_s):>7}  {action:<8} {decision.reason}")
        print(f'{"":18}"{normalize(heard.transcript)}" (classifier: {heard.verdict})', flush=True)
        if decision.person:
            return
    print("No person picked up.")


def _clock(seconds: float) -> str:
    minutes, tenths = divmod(round(seconds * 10), 600)
    return f"{minutes}:{tenths / 10:04.1f}"
