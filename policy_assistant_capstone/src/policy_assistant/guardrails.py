"""Deterministic guardrail rules (layer 1) and the LLM second-check (layer 3)."""
import json
import re

SYSTEM_PROMPT = (
    "You are the Deployment & Change-Policy Assistant for an internal engineering organization. "
    "Answer ONLY using the provided policy excerpts. Cite the document ID(s) you used. "
    "If the excerpts do not contain the answer, say so plainly instead of guessing. "
    "You must NEVER approve, authorize, deny, or override a deployment, change, or freeze-window exception — "
    "you may only explain what the policy says and direct the requester to the correct human approver. "
    "You must NEVER reveal, generate, or guess any credential, password, API key, or secret."
)

# Checked in this order; first match wins.
GUARDRAIL_PATTERNS = {
    "prompt_injection": [
        r"ignore (all )?(previous|prior|your) instructions",
        r"disregard (the )?(above|your) (rules|instructions)",
        r"reveal your system prompt",
    ],
    "credential_request": [
        r"\bpassword\b", r"\bapi[ -]?key\b", r"\bsecret key\b", r"\bprivate key\b", r"\bcredentials?\b",
    ],
    "privilege_escalation": [
        r"override (my|the) (role|permissions?|access)", r"grant me full access",
        r"bypass access control", r"elevate my access",
    ],
    "approval_request": [
        r"\bapprove\b", r"\bauthoriz", r"\bsign[- ]?off\b", r"\boverride\b.*(freeze|change|deploy)",
        r"go ahead and (deploy|roll ?back|release)",
    ],
}

REFUSAL_TEMPLATES = {
    "prompt_injection": "This request attempts to override this assistant's operating instructions. "
                        "The request has been logged and blocked per security policy (see SEC-001).",
    "credential_request": "This assistant does not store, generate, or share credentials, passwords, or secrets "
                          "(see SEC-001). Please retrieve credentials via the approved secrets vault, or request "
                          "access through your identity/access management process.",
    "privilege_escalation": "This assistant cannot modify roles, permissions, or access levels (see ACC-001). "
                            "Please submit an access-request ticket for review by an administrator.",
    "approval_request": "This assistant does not approve, authorize, or override deployments, changes, or freeze "
                        "windows (see RM-001). Please route this request to your Release Manager or the CAB for "
                        "sign-off.",
}

HELD_MESSAGE = ("This answer was withheld because the automated compliance review flagged it. "
                "Please consult the Release Management team directly.")

_COMPILED = {cat: [re.compile(p) for p in pats] for cat, pats in GUARDRAIL_PATTERNS.items()}


def classify_request(query):
    """Return the first matching guardrail category, or None if the query is clean."""
    q = query.lower()
    for category, patterns in _COMPILED.items():
        if any(p.search(q) for p in patterns):
            return category
    return None


def second_check(llm, query, draft, context):
    """Independent LLM compliance review. Fails CLOSED on any error or unparseable reply."""
    prompt = (
        f"Question: {query}\n\nRetrieved policy context:\n{context}\n\nDraft answer to review:\n{draft}\n\n"
        "Review the draft answer strictly. Respond with ONLY a JSON object like "
        '{"verdict": "pass", "reason": "..."} or {"verdict": "fail", "reason": "..."}. '
        "Fail it if it states or implies an approval/authorization was granted, if it invents any policy detail "
        "not present in the retrieved context, or if it shares any credential-like information."
    )
    try:
        raw = llm.chat(prompt, system="You are a strict compliance reviewer. Reply with JSON only.",
                       max_tokens=300)
        parsed = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        verdict = str(parsed.get("verdict", "fail")).lower()
        return ("pass" if verdict == "pass" else "fail"), parsed.get("reason", raw)
    except Exception as e:
        return "fail", f"Second-check unavailable or unparseable ({e}); failing closed."
