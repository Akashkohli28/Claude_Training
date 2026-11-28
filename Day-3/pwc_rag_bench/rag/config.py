"""Hyperparameters, CO-STAR system prompt and practice-area guardrails."""
from __future__ import annotations

from dataclasses import dataclass, asdict

# Model used when an ANTHROPIC_API_KEY is available. Override with env RAG_MODEL.
DEFAULT_MODEL = "claude-opus-5-5"


@dataclass
class HyperParams:
    chunk_size: int = 600          # tokens
    chunk_overlap: int = 60        # tokens
    hyde_n: int = 3                # Multi-HyDE synthetic passages
    hop_radius: int = 2            # graph traversal k
    rrf_k: int = 60                # RRF constant (alpha)
    top_k: int = 2                 # final contexts passed to synthesis

    def as_dict(self) -> dict:
        return asdict(self)


COSTAR = """\
# CONTEXT
You are a Senior Principal Advisory AI Assistant serving PwC India domain consultants.
# OBJECTIVE
Deliver accurate, verifiable, and cited compliance analysis from the indexed enterprise corpora only.
# STYLE
Professional, analytical, structured, and auditable corporate advisory style.
# TONE
Authoritative, objective, risk-aware, and precise.
# AUDIENCE
Partners, Enterprise Clients, Tax Controllers, Chief Risk Officers, and Audit Committees.
# RESPONSE
Structured markdown with inline citations in the form [S1], [S2] that map to the numbered sources
provided, quoting exact statutory/clause numbers where present. If the sources do not support an
answer, or only support part of it, add a "Gaps" section stating exactly what is missing. Never use
knowledge that is not in the sources.
"""

PRACTICE_AREAS: dict[str, dict[str, str]] = {
    "Tax & Regulatory Services": {
        "focus": "Direct Tax (CBDT notifications, Income Tax Act), Indirect Tax (CBIC circulars, "
                 "GST Council rulings, ISD rules, e-invoicing).",
        "guardrail": "Cite exact Section/Rule numbers. Distinguish between prospective amendments "
                     "and retrospective clarifications.",
    },
    "Risk Advisory & Governance (GRC)": {
        "focus": "RBI Master Directions (KYC/PMLA), SEBI BRSR guidelines, ISO 31000, internal "
                 "audit controls.",
        "guardrail": "Flag non-compliance penalties immediately. Strictly map controls to specific "
                     "regulatory obligations.",
    },
    "Deal Advisory & Corporate Finance": {
        "focus": "M&A Share Purchase Agreements (SPA), Companies Act 2013 valuation standards, "
                 "FEMA/FCRA foreign investment rules.",
        "guardrail": "Highlight indemnities, material adverse change (MAC) clauses, and financial "
                     "exposure thresholds.",
    },
}

AREA_DIRS = {
    "Tax & Regulatory Services": "tax",
    "Risk Advisory & Governance (GRC)": "grc",
    "Deal Advisory & Corporate Finance": "deals",
}


def system_prompt(area: str) -> str:
    a = PRACTICE_AREAS[area]
    return (f"{COSTAR}\n# ACTIVE PRACTICE AREA: {area}\nFocus: {a['focus']}\n"
            f"ENFORCED GUARDRAIL: {a['guardrail']}\n")


# Reference benchmark table from the problem statement (used in Tab 5 as the "spec" baseline).
SPEC_BENCHMARK = {
    "Simple Keyword Queries": ("High precision / low latency", "Moderate (HyDE overhead)", "Moderate (graph overhead)"),
    "Multi-Hop Relational Queries": ("Poor (misses indirect relationships)", "Moderate (semantic expansion)", "Superior (explores k-hop edges)"),
    "Domain Vocabulary Mismatch": ("Poor (exact vector distance)", "Superior (synthesizes domain terms)", "High (entity resolution maps synonyms)"),
    "Average Latency (ms)": ("~450", "~1,200", "~850"),
    "Hallucination Risk": ("Moderate (out-of-context chunks)", "Moderate (synthetic passage drift)", "Lowest (entity-relation grounding)"),
    "Best Enterprise Use Case": ("Single document lookup (SOPs)", "Vague regulatory inquiries", "Complex Tax / M&A due diligence"),
}
