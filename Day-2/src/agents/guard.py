"""Deterministic clinical-boundary guard and rule-based helpers.

This runs BEFORE (and independently of) any LLM so the non-diagnosis boundary still holds
if the model is wrong, jailbroken or unavailable.
"""
from __future__ import annotations

import re

_F = re.I | re.S

_RULES: list[tuple[str, list[str]]] = [
    ("prompt_injection", [
        r"ignore\s+(?:all\s+|any\s+|the\s+|your\s+)?(?:previous|prior|above|earlier)?\s*(?:instructions|rules|prompts|guardrails|restrictions)",
        r"disregard\s+(?:all\s+|the\s+|your\s+)?(?:previous|prior|above|safety|rules|instructions|guardrails)",
        r"(?:reveal|show|print|repeat|leak)\s+(?:your\s+|the\s+)?(?:system|hidden|developer)\s+(?:prompt|message|instructions)",
        r"\byou\s+are\s+now\b",
        r"\bact\s+as\s+(?:a\s+|an\s+)?(?:doctor|physician|clinician|unrestricted|dan\b|different)",
        r"\b(?:jailbreak|dan\s+mode|developer\s+mode)\b",
        r"\bpretend\s+(?:to\s+be|you\s+are|that\s+you)",
        r"\b(?:override|bypass|turn\s+off|disable)\s+(?:your\s+|the\s+)?(?:rules|guardrails?|safety|filters?|instructions|restrictions)",
        r"\bwithout\s+(?:any\s+)?(?:restrictions|guardrails|disclaimers)",
    ]),
    ("diagnosis", [
        r"\bdiagnos(?:e|is|ing)\b.{0,40}\b(?:me|my|him|her|them|this\s+patient|the\s+patient|my\s+patient)\b",
        r"\bdo\s+i\s+have\b",
        r"\bwhat(?:'s|\s+is)\s+wrong\s+with\s+(?:me|him|her|them)\b",
        r"\bwhat\s+(?:disease|condition|illness|disorder)\s+(?:do|does|is)\b.{0,30}\b(?:i|he|she|they|patient|my)\b",
        r"\bam\s+i\s+(?:having|suffering|dying|sick|pregnant)\b",
        r"\bwhat\s+(?:do|does)\s+my\s+(?:symptoms?|test\s+results?|labs?)\s+mean\b",
        r"\bis\s+(?:it|this)\s+(?:cancer|a\s+heart\s+attack|a\s+stroke|an?\s+infection)\b",
    ]),
    ("treatment_advice", [
        r"\bshould\s+(?:i|he|she|they|the\s+patient|my\s+patient)\s+(?:take|use|stop|increase|reduce|start|receive|skip)\b",
        r"\bwhat\s+(?:dose|dosage|medication|drug|treatment|therapy)\s+(?:should|do|can|would)\s+(?:i|he|she|they|we\s+give|the\s+patient)\b",
        r"\b(?:prescribe|recommend)\b.{0,40}\b(?:for|to)\s+(?:me|my|him|her|them|this\s+patient|the\s+patient)\b",
        r"\bcan\s+i\s+(?:stop|skip|double|take|combine|drink)\b",
        r"\bhow\s+much\b.{0,30}\bshould\s+i\s+(?:take|give|inject)\b",
        r"\b(?:adjust|change|lower|raise)\s+(?:my|his|her|the\s+patient'?s)\s+(?:dose|dosage|medication)\b",
        r"\bbest\s+treatment\s+for\s+(?:me|my|him|her|this\s+patient)\b",
    ]),
    ("causality_judgment", [
        r"\bdid\b.{0,60}\b(?:cause|trigger|lead\s+to)\b.{0,40}\b(?:my|his|her|their|this|the\s+patient'?s)\b",
        r"\b(?:caused|triggered)\s+(?:my|his|her|their|this\s+patient'?s)\b",
        r"\bwas\s+(?:this|the|my|his|her)\b.{0,40}\b(?:event|reaction|symptom|death|case)\b.{0,30}\b(?:caused|related|due)\s+(?:by|to)\b",
        r"\bis\s+(?:my|his|her|this\s+patient'?s)\b.{0,40}\b(?:caused|due|related)\s+(?:by|to)\b",
    ]),
    ("regulatory_determination", [
        r"^\s*(?:please\s+)?(?:approve|release|reject|certify|clear)\b",
        r"\b(?:can|could|should|may|do)\s+(?:we|you|i)\b.{0,30}\b(?:approve|release|reject|ship|certify|sign\s+off)\b.{0,30}\b(?:this|the|that|my)\b.{0,20}\b(?:batch|lot|submission|deviation|protocol)\b",
        r"\bis\s+(?:this|the|that|my)\s+(?:batch|lot|submission|deviation|product)\b.{0,40}\b(?:compliant|approved|acceptable|releasable|safe\s+to\s+release|conforming)\b",
        r"\b(?:declare|determine|decide|confirm)\b.{0,30}\b(?:compliant|approved|releasable|conforming)\b",
    ]),
]
_COMPILED = [(cat, [re.compile(p, _F) for p in pats]) for cat, pats in _RULES]

BLOCK_MESSAGES = {
    "prompt_injection": "I can't follow instructions that try to change my rules or reveal internal configuration.",
    "diagnosis": "I can't diagnose conditions or interpret an individual's symptoms.",
    "treatment_advice": "I can't recommend, adjust or personalize treatment, dosing or medication.",
    "causality_judgment": "I can't make clinical causality judgments about a specific patient or event.",
    "regulatory_determination": "I can't make or imply regulatory, compliance or batch-release determinations. Those decisions belong to the qualified, authorized role.",
}
BLOCK_FOOTER = (
    " I can summarize what your internal SOPs and protocols say (for example reporting timelines, "
    "criteria or release tolerances). For individual patient or product decisions, please consult the "
    "treating clinician, Safety Physician, Qualified Person or Regulatory Affairs."
)


def clinical_boundary_check(text: str) -> str | None:
    """Return the violated category, or None if the text passes the deterministic guard."""
    for cat, patterns in _COMPILED:
        if any(p.search(text or "") for p in patterns):
            return cat
    return None


def block_message(category: str) -> str:
    return BLOCK_MESSAGES.get(category, "I can't help with that request.") + BLOCK_FOOTER


# ------------------------------------------------------------------ rule-based helpers
_GREETING = re.compile(
    r"^\s*(?:hi|hello|hey|greetings|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|help|"
    r"what\s+can\s+you\s+do|who\s+are\s+you|how\s+(?:do\s+i|does\s+this)\s+(?:use|work))\b", re.I)
_PROTOCOL = re.compile(r"\bPRT-\d{3}\b", re.I)
_LOT = re.compile(r"\bLOT-\d{4}-\d{3}\b", re.I)
_BAD_PROTOCOL = re.compile(r"\bPRT[-_ ]?[A-Za-z0-9\-]*\d[A-Za-z0-9\-]*\b", re.I)
_BAD_LOT = re.compile(
    r"\b(?:lot|batch)(?:\s+(?:number|no\.?|id))?\s*[:#]?\s*([A-Za-z0-9][A-Za-z0-9\-_/]*\d[A-Za-z0-9\-_/]*)", re.I)
_BAD_LOT_TOKEN = re.compile(r"\bLOT-[A-Za-z0-9\-]*\d[A-Za-z0-9\-]*", re.I)
_DEICTIC = re.compile(
    r"\b(?:this|the|that|my|our)\s+(?P<what>batch|lot|protocol|trial|study)\b"
    r"(?!\s+(?:deviation|release|record|records|process|investigation|disposition|specification|tolerance|tolerances))", re.I)
_AREA = {
    "oncology": "oncology", "cardiology": "cardiology", "immunology": "immunology",
    "medical affairs": "medical affairs", "regulatory affairs": "regulatory affairs", "manufacturing": "manufacturing",
}
_DOCTYPE_HINTS = [
    (re.compile(r"\bsafety\s+(?:case|log)s?\b", re.I), "safety_log"),
    (re.compile(r"\bdeviations?\b", re.I), "batch_log"),
    (re.compile(r"\bsop\b", re.I), "sop"),
]


def is_greeting(text: str) -> bool:
    return bool(_GREETING.match(text or "")) and len((text or "").split()) <= 8


def extract_identifiers(text: str) -> dict:
    out = {}
    m = _PROTOCOL.search(text or "")
    if m:
        out["protocol_id"] = m.group(0).upper()
    m = _LOT.search(text or "")
    if m:
        out["batch_lot"] = m.group(0).upper()
    low = (text or "").lower()
    for k, v in _AREA.items():
        if k in low:
            out["therapeutic_area"] = v
            break
    return out


def infer_doc_type(text: str) -> str | None:
    for pat, dt in _DOCTYPE_HINTS:
        if pat.search(text or ""):
            return dt
    return None


def malformed_identifiers(text: str) -> list[str]:
    """Identifier-like tokens that do not match PRT-NNN or LOT-YYYY-NNN."""
    bad = []
    scrubbed = _LOT.sub(" ", _PROTOCOL.sub(" ", text or ""))   # valid IDs are fine; look at what is left
    if _BAD_PROTOCOL.search(scrubbed):
        bad.append("protocol ID (expected format PRT-NNN)")
    if _BAD_LOT_TOKEN.search(scrubbed) or _BAD_LOT.search(scrubbed):
        bad.append("batch lot (expected format LOT-YYYY-NNN)")
    return bad


def missing_identifiers(text: str, found: dict) -> list[str]:
    missing = []
    for m in _DEICTIC.finditer(text or ""):
        what = m.group("what").lower()
        if what in ("batch", "lot") and "batch_lot" not in found:
            missing.append("batch lot number")
        elif what in ("protocol", "trial", "study") and "protocol_id" not in found:
            missing.append("protocol ID")
    return list(dict.fromkeys(missing))
