import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pickup_detector import audio
from pickup_detector.cli import main

EXAMPLES = Path(__file__).parent.parent / "examples"


def actions(output):
    """The time and action columns of a timeline."""
    return [line[9:17].strip() for line in output.splitlines() if line[:7].strip()[:1].isdigit()]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("long_hold", ["wait"] * 7 + ["PERSON"]),
        ("hello_twice", ["wait"] * 3 + ["PERSON"]),
        ("stay_prompt", ["press 2", "wait", "wait", "press 4", "wait", "say yes"]),
    ],
)
def test_examples(capsys, name, expected):
    assert main(["replay", str(EXAMPLES / f"{name}.jsonl")]) == 0
    output = capsys.readouterr().out
    assert actions(output) == expected
    assert ("No person picked up." in output) == ("PERSON" not in expected)


def write_clips(path, *clips):
    path.write_text("\n".join(json.dumps(clip) for clip in clips) + "\n")
    return str(path)


def test_replay_stops_at_the_pickup(tmp_path, capsys):
    hello = {"start": 70, "end": 74, "silence_before": 2, "transcript": "Hi, this is Robin."}
    file = write_clips(tmp_path / "a.jsonl", hello, {"start": 80, "end": 84})
    assert main(["replay", file]) == 0
    assert actions(capsys.readouterr().out) == ["PERSON"]


def test_blank_lines_are_skipped(tmp_path, capsys):
    file = tmp_path / "a.jsonl"
    file.write_text('\n{"start": 1, "end": 2}\n\n')
    assert main(["replay", str(file)]) == 0
    assert actions(capsys.readouterr().out) == ["wait"]


def test_times_roll_over_at_the_minute(tmp_path, capsys):
    main(["replay", write_clips(tmp_path / "a.jsonl", {"start": 1, "end": 59.96}, {"start": 60, "end": 725})])
    output = capsys.readouterr().out
    assert " 1:00.0  " in output
    assert "12:05.0  " in output


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ("{not json", "Expecting"),
        ("[1, 2]", "object"),
        ('{"start": 1}', "missing field 'end'"),
        ('{"start": 1, "end": "soon"}', "could not convert"),
        ('{"start": 1, "end": null}', "NoneType"),
        ('{"start": 1, "end": 2, "verdict": "maybe"}', "maybe"),
        ('{"start": 1, "end": 2, "transcript": 5}', "transcript"),
        ('{"start": 2, "end": 1}', "time order"),
        ('{"start": NaN, "end": 1}', "time order"),
    ],
)
def test_a_bad_line_is_named(tmp_path, capsys, line, problem):
    file = tmp_path / "a.jsonl"
    file.write_text('{"start": 0, "end": 1}\n' + line)
    assert main(["replay", str(file)]) == 2
    error = capsys.readouterr().err
    assert "line 2" in error
    assert problem in error


def test_clips_must_be_in_order(tmp_path, capsys):
    file = write_clips(tmp_path / "a.jsonl", {"start": 5, "end": 6}, {"start": 1, "end": 2})
    assert main(["replay", file]) == 2
    assert "time order" in capsys.readouterr().err


def test_a_missing_file(capsys):
    assert main(["replay", "no-such-file.jsonl"]) == 2
    assert "cannot read no-such-file.jsonl" in capsys.readouterr().err


@pytest.mark.parametrize("module", ["faster_whisper", "silero_vad"])
def test_listen_without_the_audio_extra(monkeypatch, capsys, module):
    monkeypatch.setattr(audio, "load_audio", lambda path: np.zeros(0, dtype=np.float32))
    monkeypatch.setitem(sys.modules, "torch", object())
    monkeypatch.setitem(sys.modules, module, None)
    if module == "faster_whisper":
        monkeypatch.setattr(audio, "silero_speech_probability", lambda: None)
    assert main(["listen", "call.wav"]) == 2
    assert "uv sync --extra audio" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (FileNotFoundError("no such file"), "cannot read call.wav: no such file"),
        (IndexError("tuple index out of range"), "call.wav holds no audio"),
    ],
)
def test_listen_with_an_unusable_file(monkeypatch, capsys, failure, message):
    def fail(path):
        raise failure

    monkeypatch.setattr(audio, "load_audio", fail)
    assert main(["listen", "call.wav"]) == 2
    assert message in capsys.readouterr().err


def test_listen_prints_the_same_timeline(monkeypatch, capsys):
    """The models are replaced: loud chunks are speech, and every clip says the same thing."""
    call = np.concatenate([np.zeros(512 * 60), np.full(512 * 60, 0.1), np.zeros(512 * 60)]).astype(np.float32)
    monkeypatch.setattr(audio, "load_audio", lambda path: call)
    monkeypatch.setattr(audio, "silero_speech_probability", lambda: lambda chunk: float(chunk[0] > 0))
    monkeypatch.setattr(audio, "whisper_transcriber", lambda name: lambda samples: f"Hello from {name}")
    assert main(["listen", "call.wav", "--whisper-model", "tiny.en"]) == 0
    output = capsys.readouterr().out
    assert actions(output) == ["PERSON"]
    assert "Hello from tiny.en" in output


def test_the_classifier_needs_settings(monkeypatch, capsys):
    monkeypatch.delenv("PICKUP_BASE_URL", raising=False)
    assert main(["listen", "call.wav", "--classifier"]) == 2
    assert "PICKUP_BASE_URL" in capsys.readouterr().err


def test_a_command_is_required():
    with pytest.raises(SystemExit):
        main([])
