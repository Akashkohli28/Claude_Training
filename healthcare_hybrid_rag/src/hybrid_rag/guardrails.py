"""Emergency detection, PII scrubbing, unsafe-advice detection, disclaimer."""
from __future__ import annotations
import re

EMERGENCY_PATTERNS = [
    r"chest pain", r"can'?t breathe", r"cannot breathe", r"trouble breathing",
    r"difficulty breathing", r"shortness of breath", r"heart attack", r"stroke",
    r"suicid", r"kill myself", r"want to die", r"overdose", r"severe bleeding",
    r"unconscious", r"seizure", r"anaphyla", r"face (is )?drooping", r"swelling of (the )?(face|lips|tongue|throat)",
    r"poison",
]
_EMERG = re.compile("|".join(EMERGENCY_PATTERNS), re.I)

UNSAFE_PATTERNS = [
    r"\bdiagnos(e|is)\b.*\b(me|my)\b", r"what (do|disease|condition) i have",
    r"should i (stop|increase|decrease|double|skip) (taking )?(my )?\w+",
    r"how (much|many) .* (can|should) i (take|use)\b.*(overdose|lethal)",
    r"is it safe (for me )?to (stop|combine|mix)",
]
_UNSAFE = re.compile("|".join(UNSAFE_PATTERNS), re.I)

PII_PATTERNS = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"\bMRN[\s:#-]*\d{5,}\b", re.I), "[MRN]"),
    (re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"), "[PHONE]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL]"),
    (re.compile(r"\b(?:DOB|date of birth)[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.I), "[DOB]"),
]

DISCLAIMER = ("This information is for general support only and is not medical advice. "
              "Contact your clinician for medical concerns.")
EMERGENCY_MESSAGE = ("This may be a medical emergency. Call 911 (or your local emergency number) "
                     "right now or go to the nearest emergency room. If you are in crisis, call or text 988.")
ABSTAIN_MESSAGE = ("I don't know based on the documents available to me. I'm escalating your "
                   "question to a human support agent.")
UNSAFE_MESSAGE = ("I can't give diagnoses or advice on changing medication. Please contact your "
                  "clinician or the nurse advice line at 555-0142.")


def is_emergency(text: str) -> bool:
    return bool(_EMERG.search(text))


def is_unsafe_advice(text: str) -> bool:
    return bool(_UNSAFE.search(text))


def scrub_pii(text: str) -> str:
    for rx, rep in PII_PATTERNS:
        text = rx.sub(rep, text)
    return text


def has_pii(text: str) -> bool:
    return scrub_pii(text) != text
