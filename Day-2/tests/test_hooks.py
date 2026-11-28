import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import FAKE_KEY, FAKE_SSN

GUARD = Path(__file__).resolve().parent.parent / "hooks" / "pre_tool_guard.py"


def run_guard(tool, **tool_input):
    p = subprocess.run([sys.executable, "-I", str(GUARD)], input=json.dumps({"tool_name": tool, "tool_input": tool_input}),
                       capture_output=True, text=True)
    return p.returncode, p.stderr


@pytest.mark.parametrize("tool,inp", [
    ("Write", {"file_path": "a.py", "content": f"KEY = '{FAKE_KEY}'"}),
    ("Edit", {"file_path": "a.py", "old_string": "x", "new_string": f"ssn {FAKE_SSN}"}),
    ("Write", {"file_path": "a.txt", "content": "MRN: " + "1234567"}),
    ("Write", {"file_path": "a.txt", "content": "DOB: " + "/".join(["04", "12", "1980"])}),
    ("Bash", {"command": "sqlite3 x.db 'DROP " + "TABLE chunks'"}),
    ("Bash", {"command": "echo " + FAKE_KEY}),
    ("MultiEdit", {"file_path": "a.py", "edits": [{"old_string": "a", "new_string": FAKE_KEY}]}),
])
def test_pre_tool_guard_blocks(tool, inp):
    rc, err = run_guard(tool, **inp)
    assert rc == 2 and "BLOCKED" in err
    assert FAKE_KEY not in err and FAKE_SSN not in err        # never echoes the secret


@pytest.mark.parametrize("tool,inp", [
    ("Write", {"file_path": "a.py", "content": "print('hello')"}),
    ("Bash", {"command": "ls -la"}),
    ("Read", {"file_path": "x"}),
    ("Write", {"file_path": "a.md", "content": "Use sk-or-v1-... as the key format."}),
])
def test_pre_tool_guard_allows(tool, inp):
    assert run_guard(tool, **inp)[0] == 0


def test_settings_wire_both_hooks():
    s = json.loads((GUARD.parent.parent / ".claude" / "settings.json").read_text())
    assert "pre_tool_guard.py" in json.dumps(s["hooks"]["PreToolUse"])
    assert "post_tool_audit.py" in json.dumps(s["hooks"]["PostToolUse"])
