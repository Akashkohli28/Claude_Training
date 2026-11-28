"""SHA-256 hash-chained JSONL audit log (metadata only - never prompts, PHI or secrets)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

GENESIS = "0" * 64


def _digest(prev: str, record: dict) -> str:
    body = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((prev + body).encode("utf-8")).hexdigest()


def append_chained(path: Path, record: dict) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prev = GENESIS
    if path.exists():
        with path.open("rb") as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        if lines:
            try:
                prev = json.loads(lines[-1]).get("hash", GENESIS)
            except ValueError:
                prev = GENESIS
    rec = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **record, "prev_hash": prev}
    rec["hash"] = _digest(prev, {k: v for k, v in rec.items() if k != "hash"})
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def read_entries(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except ValueError:
                out.append({"corrupt_line": True})
    return out


def verify_chain(path: Path) -> tuple[bool, str]:
    prev = GENESIS
    for n, rec in enumerate(read_entries(path), 1):
        if rec.get("corrupt_line"):
            return False, f"entry {n}: unreadable"
        if rec.get("prev_hash") != prev:
            return False, f"entry {n}: prev_hash mismatch (chain broken)"
        expect = _digest(prev, {k: v for k, v in rec.items() if k != "hash"})
        if rec.get("hash") != expect:
            return False, f"entry {n}: hash mismatch (entry altered)"
        prev = rec["hash"]
    return True, "chain intact"
