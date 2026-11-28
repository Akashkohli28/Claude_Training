"""PHI/PII redaction. Runs before chunking and before any external LLM call."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_NAME = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}"

# (label, compiled pattern, replacement). Order matters: specific before generic.
_PATTERNS: list[tuple[str, re.Pattern, str]] = [
    ("SSN", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"), "[SSN]"),
    ("MRN", re.compile(r"\b(MRN|medical\s+record\s+(?:number|no\.?))(\s*[:#]?\s*)\d{4,}", re.I), r"\1\2[MRN]"),
    (
        "DOB",
        re.compile(
            r"\b(DOB|date\s+of\s+birth|born(?:\s+on)?)(\s*[:=]?\s*)"
            r"(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}-\d{2}-\d{2})",
            re.I,
        ),
        r"\1\2[DOB]",
    ),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), "[EMAIL]"),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?1[\s.-])?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"), "[PHONE]"),
    (
        "ADDRESS",
        re.compile(r"\b\d{1,5}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr)\b\.?"),
        "[ADDRESS]",
    ),
    ("NAME", re.compile(rf"\b((?:Patient|Subject)(?:\s+Name)?\s*[:\-]?\s*)({_NAME})"), r"\1[NAME]"),
    ("NAME", re.compile(rf"\b(Mr\.|Mrs\.|Ms\.|Mx\.)\s+({_NAME}|[A-Z][a-z]+)"), r"\1 [NAME]"),
]


@dataclass
class RedactionResult:
    text: str
    counts: dict = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def redact(text: str) -> RedactionResult:
    """Replace PHI/PII with typed placeholders and report counts (never the matches)."""
    counts: dict = {}
    out = text or ""
    for label, pattern, repl in _PATTERNS:
        out, n = pattern.subn(repl, out)
        if n:
            counts[label] = counts.get(label, 0) + n
    return RedactionResult(text=out, counts=counts)


def contains_phi(text: str) -> bool:
    return redact(text).total > 0
