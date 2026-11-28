#!/usr/bin/env python3
"""PostToolUse hook: append one line per file edit to logs/dev_audit.log.

Reads the hook payload JSON from stdin and uses ONLY: tool_name, tool_input.file_path, cwd.
It deliberately never logs file contents, edit strings, or any other tool_input field.
Output line: <UTC timestamp> | <tool_name> | <path relative to project>
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        tool = str(payload.get("tool_name", "unknown"))
        file_path = (payload.get("tool_input") or {}).get("file_path")
        if not file_path:
            return 0  # nothing relevant to record
        project = Path(payload.get("cwd") or ".").resolve()
        try:
            shown = str(Path(file_path).resolve().relative_to(project))
        except ValueError:
            shown = Path(file_path).name  # outside project: filename only
        log = project / "logs" / "dev_audit.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{stamp} | {tool} | {shown}\n")
    except Exception as exc:  # never block development because of logging
        print(f"log_edit hook error: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
