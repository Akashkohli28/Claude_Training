"""STEP 2/3 - Entity-relation extraction and entity normalisation (alias resolution)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .llm import get_llm, llm_available

# Canonical entity -> aliases. Used for normalisation ("CBDT" == "Income Tax Dept" == "Tax Authority").
ALIASES: dict[str, list[str]] = {
    "CBDT": ["CBDT", "Central Board of Direct Taxes", "Income Tax Department", "Income Tax Dept",
             "Income-tax Department", "Tax Authority", "the Department"],
    "CBIC": ["CBIC", "Central Board of Indirect Taxes and Customs", "Customs Board"],
    "GST Council": ["GST Council", "Goods and Services Tax Council"],
    "RBI": ["RBI", "Reserve Bank of India", "Reserve Bank", "the Regulator", "Central Bank"],
    "SEBI": ["SEBI", "Securities and Exchange Board of India", "Securities Regulator"],
    "FIU-IND": ["FIU-IND", "Financial Intelligence Unit", "FIU"],
    "PMLA": ["PMLA", "Prevention of Money Laundering Act", "Money Laundering Act"],
    "KYC": ["KYC", "Know Your Customer", "customer due diligence", "CDD"],
    "Income Tax Act": ["Income Tax Act", "Income-tax Act", "IT Act"],
    "Companies Act 2013": ["Companies Act 2013", "Companies Act", "the Act"],
    "FEMA": ["FEMA", "Foreign Exchange Management Act"],
    "FCRA": ["FCRA", "Foreign Contribution Regulation Act"],
    "MAC": ["MAC", "Material Adverse Change", "Material Adverse Effect", "MAE"],
    "SPA": ["SPA", "Share Purchase Agreement", "Purchase Agreement"],
    "ISD": ["ISD", "Input Service Distributor"],
    "e-invoicing": ["e-invoicing", "e-invoice", "electronic invoicing", "IRN"],
    "BRSR": ["BRSR", "Business Responsibility and Sustainability Report"],
    "ISO 31000": ["ISO 31000", "ISO31000"],
    "Internal Audit": ["Internal Audit", "internal audit controls", "IA function"],
    "Indemnity": ["Indemnity", "indemnification", "indemnities", "indemnify", "indemnified"],
    "Escrow": ["Escrow", "escrow account", "escrow amount"],
    "Buyer": ["Buyer", "Purchaser", "Acquirer"],
    "Seller": ["Seller", "Vendor", "Promoter Seller"],
    "Target Company": ["Target Company", "Target", "the Company"],
    "Penalty": ["penalty", "penalties", "monetary penalty", "fine"],
    "Tax Deducted at Source": ["TDS", "Tax Deducted at Source", "withholding tax"],
    "Valuation Report": ["Valuation Report", "registered valuer report", "valuation"],
}
_ALIAS_TO_CANON = {a.lower(): c for c, al in ALIASES.items() for a in al}
_ALIAS_RE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(a) for al in ALIASES.values() for a in al), key=len, reverse=True)) + r")\b",
    re.I,
)
_PROVISION_RE = re.compile(r"\b((?:Section|Sec\.|Rule|Clause|Article|Regulation|Para(?:graph)?)\s+\d+[A-Z]?(?:\.\d+)*(?:\(\w+\))*|Control\s+C-\d+)")
_AMOUNT_RE = re.compile(r"(INR|Rs\.?|₹)\s?[\d,]+(?:\.\d+)?\s?(?:crore|lakh|million|billion)?", re.I)
_ORG_RE = re.compile(r"\b([A-Z][A-Za-z&]+(?:\s[A-Z][A-Za-z&]+)*\s(?:Ltd|Limited|Pvt|Bank|Corp|Inc|LLP))\b")

RELATION_VERBS = [
    ("supersedes", r"supersed\w*|replac\w*"), ("amends", r"amend\w*|modif\w*"),
    ("issues", r"issu\w*|notif\w*|publish\w*"), ("mandates", r"mandat\w*|requir\w*|shall|must|oblig\w*"),
    ("penalises", r"penali\w*|fine\w*|punish\w*|liable"), ("applies_to", r"appl\w+ to|applicable|covers?"),
    ("governed_by", r"governed by|subject to|under|pursuant to|in accordance with"),
    ("indemnifies", r"indemnif\w*"), ("triggers", r"trigger\w*|results? in|leads? to"),
    ("reports_to", r"report\w* to|file\w* with|submit\w* to"), ("defines", r"defin\w*|means"),
    ("exempts", r"exempt\w*|except\w*"), ("requires_approval_of", r"approval of|approved by|consent of"),
]


def canon(name: str) -> str:
    return _ALIAS_TO_CANON.get(name.strip().lower(), name.strip())


@dataclass(frozen=True)
class Triple:
    head: str
    rel: str
    tail: str
    chunk_id: str


def extract_entities(text: str) -> list[str]:
    ents: list[str] = []
    for m in _ALIAS_RE.finditer(text):
        ents.append(canon(m.group(1)))
    ents += [m.group(1).strip() for m in _PROVISION_RE.finditer(text)]
    ents += [m.group(0).strip() for m in _AMOUNT_RE.finditer(text)]
    ents += [m.group(1).strip() for m in _ORG_RE.finditer(text)]
    seen: dict[str, None] = {}
    for e in ents:
        seen.setdefault(e, None)
    return list(seen)


def _rule_triples(text: str, chunk_id: str) -> list[Triple]:
    out: list[Triple] = []
    for sent in re.split(r"(?<=[.;])\s+|\n", text):
        if len(sent) < 15:
            continue
        spans: list[tuple[int, int, str]] = []
        for rx, fn in ((_ALIAS_RE, lambda m: canon(m.group(1))), (_PROVISION_RE, lambda m: m.group(1).strip()),
                       (_ORG_RE, lambda m: m.group(1).strip())):
            for m in rx.finditer(sent):
                spans.append((m.start(), m.end(), fn(m)))
        spans.sort()
        # drop overlapping spans
        ded: list[tuple[int, int, str]] = []
        for s in spans:
            if ded and s[0] < ded[-1][1]:
                continue
            ded.append(s)
        for (s1, e1, a), (s2, e2, b) in zip(ded, ded[1:]):
            if a == b:
                continue
            between = sent[e1:s2]
            rel = "related_to"
            for name, pat in RELATION_VERBS:
                if re.search(pat, between, re.I):
                    rel = name
                    break
            out.append(Triple(a, rel, b, chunk_id))
    return out


def _llm_triples(text: str, chunk_id: str) -> list[Triple]:
    llm = get_llm()
    prompt = (
        "Extract compliance entities and relations from the passage as JSON: "
        '{"triples":[{"head":str,"rel":str,"tail":str}]}. rel is a short snake_case verb '
        "(issues, mandates, penalises, amends, supersedes, applies_to, indemnifies, triggers ...). "
        "Use canonical names (e.g. 'CBDT' for Income Tax Department / Tax Authority). "
        "Output ONLY JSON.\n\nPASSAGE:\n" + text
    )
    out = llm.invoke(prompt).content
    if isinstance(out, list):
        out = "".join(b.get("text", "") for b in out if isinstance(b, dict))
    m = re.search(r"\{.*\}", out, re.S)
    data = json.loads(m.group(0)) if m else {"triples": []}
    return [Triple(canon(t["head"]), t["rel"], canon(t["tail"]), chunk_id)
            for t in data.get("triples", []) if t.get("head") and t.get("tail")]


def extract_triples(text: str, chunk_id: str, use_llm: bool = True) -> list[Triple]:
    base = _rule_triples(text, chunk_id)
    if use_llm and llm_available():
        try:
            return list({*base, *_llm_triples(text, chunk_id)})
        except Exception:
            pass
    return base
