#!/usr/bin/env python3
"""PreToolUse security & PHI guard for Claude Code.

Reads the pending tool call as JSON on stdin and blocks (exit code 2) any
Write/Edit/Bash call that contains:
  - a hardcoded OpenRouter API key
  - unredacted PHI-like patterns (SSN, MRN, labeled DOB)
  - destructive database statements (DROP / TRUNCATE)

The block message names the category only; it never echoes the matched text.
Detection patterns are regexes, so this file contains no literal key or PHI.
"""
import json
import re
import sys

RULES = [
    (
        "hardcoded OpenRouter API key",
        re.compile(r"sk-or-v1-[A-Za-z0-9_\-]{16,}"),
    ),
    (
        "unredacted PHI pattern (SSN)",
        re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
    ),
    (
        "unredacted PHI pattern (medical record number)",
        re.compile(r"\b(?:MRN|medical\s+record\s+(?:number|no\.?))\s*[:#]?\s*\d{5,}", re.I),
    ),
    (
        "unredacted PHI pattern (date of birth)",
        re.compile(
            r"\b(?:DOB|date\s+of\s+birth)\s*[:=]?\s*"
            r"(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}-\d{2}-\d{2})",
            re.I,
        ),
    ),
    (
        "destructive database command",
        re.compile(r"\b(?:DROP\s+(?:TABLE|DATABASE|SCHEMA|INDEX)|TRUNCATE\s+TABLE)\b", re.I),
    ),
]


def extract_text(tool_name: str, tool_input: dict) -> str:
    """Collect the text that this tool call would write or execute."""
    parts = []
    if tool_name == "Bash":
        parts.append(tool_input.get("command", ""))
    elif tool_name == "Write":
        parts.append(tool_input.get("content", ""))
    elif tool_name == "Edit":
        parts.append(tool_input.get("new_string", ""))
    elif tool_name == "MultiEdit":
        for edit in tool_input.get("edits", []) or []:
            parts.append(edit.get("new_string", ""))
    return "\n".join(p for p in parts if isinstance(p, str))


def find_violations(text: str) -> list:
    return [label for label, pattern in RULES if pattern.search(text)]


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0  # Not a parseable hook payload; do not interfere.

    tool_name = payload.get("tool_name", "")
    if tool_name not in {"Write", "Edit", "MultiEdit", "Bash"}:
        return 0

    text = extract_text(tool_name, payload.get("tool_input", {}) or {})
    violations = find_violations(text)
    if violations:
        sys.stderr.write(
            "BLOCKED by pre_tool_guard: " + "; ".join(violations) + ". "
            "Remove the secret/PHI/destructive command and retry.\n"
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
