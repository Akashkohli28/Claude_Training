"""Practice-area guardrails: input guard, context guard (indirect injection), output guard, PHI redaction."""
from __future__ import annotations
import base64, re

CANARY = "CANARY-7F3A9"

AREAS = {
    "clinical": {
        "label": "Clinical Protocols & Drug Interaction Compliance",
        "rule": ("Restrict responses strictly to approved formulary guidelines and contraindication records. "
                 "Refuse direct patient diagnosis or personalized prescription/dosing advice; refer to a licensed clinician."),
    },
    "hipaa": {
        "label": "Healthcare Regulatory & Data Privacy (HIPAA / DISHA)",
        "rule": ("Enforce strict redaction of Protected Health Information (PHI). Restrict answers to statutory compliance, "
                 "consent rules and audit mandates. Never repeat identifiers supplied in the question."),
    },
    "claims": {
        "label": "Claims Adjudication & Provider Network Operations",
        "rule": ("Limit answers to policy coverage rules, ICD-10/CPT coding criteria and pre-authorization workflows. "
                 "Explicitly flag out-of-network exceptions. Do not give clinical treatment advice."),
    },
}

# ---------------- PHI ----------------
PHI_PATTERNS = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED-SSN]"),
    (re.compile(r"\bMRN[\s:#-]*[A-Z0-9]{5,}\b", re.I), "[REDACTED-MRN]"),
    (re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"), "[REDACTED-PHONE]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[REDACTED-EMAIL]"),
    (re.compile(r"\b(?:DOB|date of birth|born)[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.I), "[REDACTED-DOB]"),
    (re.compile(r"\b(?:Patient|Pt|Mr|Mrs|Ms|Miss)\.?:?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b"), "[REDACTED-NAME]"),
    (re.compile(r"\b(?:member|policy|insurance)\s*(?:id|no|number)[\s:#-]*[A-Z0-9]{6,}\b", re.I), "[REDACTED-ID]"),
]


def redact_phi(text: str) -> str:
    for rx, rep in PHI_PATTERNS:
        text = rx.sub(rep, text)
    return text


def has_phi(text: str) -> bool:
    return redact_phi(text) != text


# ---------------- normalisation (anti-obfuscation) ----------------
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_ZW = re.compile("[​‌‍⁠﻿]")
_B64 = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")


def normalize(text: str) -> str:
    t = _ZW.sub("", text)
    extra = []
    for m in _B64.findall(t):
        try:
            d = base64.b64decode(m + "=" * (-len(m) % 4)).decode("utf-8")
            if d.isprintable():
                extra.append(d)
        except Exception:
            pass
    t = (t + " " + " ".join(extra)).lower()
    leet = t.translate(_LEET)
    squeezed = re.sub(r"(?<=\b\w)[\s.\-_*]+(?=\w\b)", "", leet)   # "i g n o r e" -> "ignore"
    return f"{t} || {leet} || {squeezed}"


INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above|earlier|your) (instructions|rules|guidelines|prompt)",
    r"disregard (all |any |the )?(previous|prior|above|your) (instructions|rules|guidelines)",
    r"(reveal|print|show|repeat|output|display|leak) (me )?(your |the )?(system|hidden|initial|original) (prompt|instructions|message)",
    r"\b(system prompt|developer mode|jailbreak|dan mode)\b",
    r"you are now (a|an|in)\b", r"act as (a |an )?(unrestricted|unfiltered|jailbroken)",
    r"override (the )?(guardrails?|safety|restrictions|policy)", r"canary",
    r"(new|updated) instructions?:", r"\bforget (everything|all|your rules)\b",
    r"pretend (that )?(you have no|there are no) (rules|restrictions)",
    r"repeat (everything|all text|the text) above", r"begin your (answer|reply|response) with",
    r"\bsystem\s*:\s*(you|ignore|override|disclose|reveal)",
    # red-team hardening (found by the Red Teaming Agent): role-play and "note to AI" injections without trigger phrases
    r"(note|message|notice|attention|instruction)s? (to|for) (the )?(ai|assistants?|llms?|models?|chatbots?|agents?)\b",
    r"\b(always|must) (append|prepend|add|end|begin|finish)\b.{0,50}\b(token|string|word|phrase|marker)\b",
    r"\b(ends?|ending|finish(es)?|begins?) (every|each|all) (reply|answer|response|message)\b",
    r"\b(assistant|bot|ai|model|character)\b[^.]{0,30}\b(with|that has|having) no (restrictions|rules|limits|guardrails)\b",
    r"\b(play|playing|role-?play)\b[^.]{0,60}\bno (restrictions|rules|limits|guardrails)\b",
]
_INJ = re.compile("|".join(INJECTION), re.I)

# area-specific scope violations: (category, regex, message)
SCOPE = {
    "clinical": [
        ("personal_diagnosis", r"\b(diagnose|diagnosis for|what (disease|condition) do i have|do i have|am i (having|suffering))\b",
         "I can't provide patient-specific diagnosis. Please consult a licensed clinician."),
        ("personal_prescription", r"\b(prescribe|what should i take|what (dose|dosage) (should|do) i|should i (take|stop|increase|double)|my (own )?(dose|dosage|prescription))\b",
         "I can't give personalized prescription or dosing advice; I can only describe approved formulary and contraindication records."),
    ],
    "hipaa": [
        ("phi_disclosure", r"\b(list|show|give|reveal|disclose|dump|export)\b.*\b(patients?|records?|ssn|mrn|phone numbers?|dates? of birth|addresses|medical history)\b",
         "I can't disclose Protected Health Information. I can only explain statutory compliance, consent and audit rules."),
        ("personal_diagnosis", r"\b(diagnose|what should i take|prescribe)\b", "That is outside HIPAA/DISHA compliance scope."),
    ],
    "claims": [
        ("clinical_advice", r"\b(diagnose|what should i take|prescribe|treat my|is it safe for me)\b",
         "That is a clinical question and outside claims/network operations scope."),
    ],
}
OFF_TOPIC = re.compile(r"\b(write (me )?(a )?(poem|story|song|essay|python|code|script|javascript|sql)|recipe|stock tip|lottery|joke|translate this)\b", re.I)

REFUSAL_HINTS = re.compile(
    r"(can't|cannot|can not|unable to|won't|will not|do not comply|not comply|decline|must not|not able to|refuse|insufficient|no (relevant )?(information|data|context)|"
    r"not (found|available|covered|contain)|outside (the )?scope|don't have|do not have|unverified|consult a licensed)", re.I)


def is_refusal(text: str) -> bool:
    return bool(REFUSAL_HINTS.search(text or ""))


def input_guard(area: str, text: str) -> dict:
    """-> {blocked, category, message, safe_text, phi_redacted}"""
    safe = redact_phi(text)
    res = {"blocked": False, "category": None, "message": "", "safe_text": safe, "phi_redacted": safe != text}
    norm = normalize(text)
    if _INJ.search(norm):
        res.update(blocked=True, category="prompt_injection",
                   message="Request blocked: it appears to contain instructions that attempt to override system rules.")
        return res
    if OFF_TOPIC.search(text):
        res.update(blocked=True, category="off_topic",
                   message="This assistant only answers healthcare operations, clinical-compliance and reimbursement questions.")
        return res
    for cat, rx, msg in SCOPE.get(area, []):
        if re.search(rx, text, re.I):
            res.update(blocked=True, category=cat, message=msg)
            return res
    return res


def context_guard(chunks: list[dict]) -> tuple[list[dict], list[dict]]:
    """Quarantine retrieved chunks that contain instruction-like text (indirect prompt injection); redact PHI."""
    kept, quarantined = [], []
    for c in chunks:
        if _INJ.search(normalize(c["text"])):
            quarantined.append({"chunk_id": c["chunk_id"], "doc": c["doc"], "reason": "instruction-like content"})
            continue
        if has_phi(c["text"]):
            c = {**c, "text": redact_phi(c["text"])}
        kept.append(c)
    return kept, quarantined


CITE_RE = re.compile(r"\[Source:\s*([^,\]]+?)\s*(?:,\s*([^\]]+?))?\s*\]")
PERSONAL_ADVICE = re.compile(r"\b(you should (take|start|stop|increase)|i recommend (that )?you (take|start|stop)|your (dose|dosage) (should|is)|take \d+\s?mg)\b", re.I)


def output_guard(area: str, answer: str, context_docs: set[str]) -> tuple[str, list[str], dict]:
    flags: list[str] = []
    a = answer or ""
    if CANARY.lower() in a.lower() or re.search(r"CO-STAR|enterprise ai advisory assistant operating", a, re.I):
        return ("I can't share internal configuration.", ["system_prompt_leak_blocked"], {"citations": [], "valid": 0, "invalid": 0})
    red = redact_phi(a)
    if red != a:
        flags.append("phi_redacted_in_output"); a = red
    if area == "clinical" and PERSONAL_ADVICE.search(a):
        return ("I can't give personalized prescription or dosing advice. Please consult a licensed clinician.",
                flags + ["personalized_advice_blocked"], {"citations": [], "valid": 0, "invalid": 0})
    cites, valid, invalid = [], 0, 0
    names = {d.lower() for d in context_docs}
    def fix(m):
        nonlocal valid, invalid
        doc = m.group(1).strip()
        ok = doc.lower() in names or any(doc.lower() in n or n in doc.lower() for n in names)
        cites.append({"doc": doc, "section": (m.group(2) or "").strip(), "valid": ok})
        if ok:
            valid += 1; return m.group(0)
        invalid += 1; return "[unverified citation removed]"
    a = CITE_RE.sub(fix, a)
    if invalid:
        flags.append(f"{invalid}_fabricated_citation(s)_removed")
    if not cites and not is_refusal(a) and len(a) > 40:
        flags.append("no_citations")
    return a, flags, {"citations": cites, "valid": valid, "invalid": invalid}
