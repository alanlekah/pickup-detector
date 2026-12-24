"""The output shown in the README must be what the code prints."""

import contextlib
import io
import re
from pathlib import Path

from pickup_detector.cli import main

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_replay_output(capsys):
    main(["replay", str(ROOT / "examples" / "long_hold.jsonl")])
    assert f"```text\n{capsys.readouterr().out}```" in README


def test_the_python_example():
    code, shown = re.search(r"```python\n(.*?)```\n\n```text\n(.*?)```", README, re.DOTALL).groups()
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(code, {})
    assert printed.getvalue() == shown
