#!/usr/bin/env python3
"""PostToolUse audit & test-runner hook for Claude Code.

Fires after Write/Edit/MultiEdit. For Python files under src/ it:
  1. runs the fast pytest suite (slow model tests are excluded), then
  2. appends a SHA-256 hash-chained entry to logs/claude_dev_audit.jsonl containing ONLY
     timestamp, relative filename, tool, line delta and test status - never file contents.
Exit code 2 feeds test failures back to Claude; everything else exits 0.
"""
import json
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
AUDIT_LOG = PROJECT / "logs" / "claude_dev_audit.jsonl"
LINE_STATE = PROJECT / "logs" / ".line_counts.json"

sys.path.insert(0, str(PROJECT))
from src.audit import append_chained  # noqa: E402  (stdlib-only module, same chain format as the app)


def _line_count(path: Path) -> int:
    try:
        return len(path.read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError:
        return 0


def _load_state() -> dict:
    try:
        return json.loads(LINE_STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def run_tests() -> tuple[str, str]:
    """Returns (status, summary). status: passed | failed | none | error."""
    if not (PROJECT / "tests").is_dir():
        return "none", "no tests directory"
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider",
             "-m", "not slow", "tests"],
            cwd=PROJECT, capture_output=True, text=True, timeout=300,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return "error", f"pytest could not complete ({type(exc).__name__})"
    tail = "\n".join(proc.stdout.strip().splitlines()[-15:])
    if proc.returncode == 0:
        return "passed", tail
    if proc.returncode == 5:  # no tests collected
        return "none", "no tests collected"
    return "failed", tail


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (ValueError, json.JSONDecodeError):
        return 0
    if payload.get("tool_name") not in {"Write", "Edit", "MultiEdit"}:
        return 0
    file_path = (payload.get("tool_input") or {}).get("file_path", "")
    if not file_path:
        return 0
    path = Path(file_path).resolve()
    try:
        rel = path.relative_to(PROJECT)
    except ValueError:
        return 0
    if rel.parts[0] != "src" or path.suffix != ".py":
        return 0

    state = _load_state()
    current = _line_count(path)
    delta = current - state.get(str(rel), 0)
    state[str(rel)] = current
    LINE_STATE.parent.mkdir(parents=True, exist_ok=True)
    LINE_STATE.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")

    status, summary = run_tests()
    append_chained(AUDIT_LOG, {
        "event": "file_modified",
        "file": str(rel),
        "tool": payload.get("tool_name"),
        "line_delta": delta,
        "tests": status,
    })
    if status == "failed":
        sys.stderr.write("pytest FAILED after editing " + str(rel) + ":\n" + summary + "\n")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
