"""Grounded answer synthesis: context-only generation, citation validation, extractive fallback."""
from __future__ import annotations

import re

from ..rag.config import SYNTHESIS_TEMPERATURE
from ..rag.redaction import redact

SYNTHESIS_SYSTEM_PROMPT = """You summarize internal pharmaceutical documents (protocols, SOPs, batch records, safety logs) for qualified staff.
STRICT RULES:
1. Answer ONLY from the numbered context passages. Do not use outside knowledge.
2. Cite every factual statement with its passage label, e.g. [S1]. Quote dosage figures, limits and warnings exactly as written; never paraphrase numbers or interaction warnings.
3. If the passages do not contain the answer, reply exactly: "The indexed documents do not contain enough information to answer this."
4. Never diagnose, recommend treatment or doses for a person, judge causality, or make regulatory/release determinations. If asked, decline.
5. Be concise (under 200 words). Do not add a disclaimer; the system appends one."""

_CITE = re.compile(r"\[S(\d+)\]")


def build_context(hits: list) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        p = h.payload
        head = f"[S{i}] {p.get('doc_id', '')} | {p.get('section', '')}"
        blocks.append(f"{head}\n{p.get('text', '')}")
    return "\n\n".join(blocks)


def extractive_answer(hits: list, limit: int = 3, max_chars: int = 600) -> str:
    out = ["Retrieved evidence (no LLM generation):"]
    for i, h in enumerate(hits[:limit], 1):
        p = h.payload
        text = p.get("text", "")
        out.append(f"\n[S{i}] {p.get('doc_id', '')} - {p.get('section', '')}\n{text[:max_chars]}{'...' if len(text) > max_chars else ''}")
    return "\n".join(out)


def synthesize(client, model: str, query: str, hits: list) -> tuple[str, str]:
    """Returns (answer, mode) where mode is 'llm' or 'extractive' (when output was not grounded)."""
    user = f"Context passages:\n\n{build_context(hits)}\n\nQuestion: {query}"
    raw = client.chat(
        model,
        [{"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT}, {"role": "user", "content": user}],
        temperature=SYNTHESIS_TEMPERATURE,
        max_tokens=600,
    )
    answer = redact(raw.strip()).text  # never let PHI-like text out in an answer
    cited = {int(n) for n in _CITE.findall(answer)}
    declined = answer.lower().startswith("the indexed documents do not contain enough information")
    if declined:
        return answer, "llm"
    if not cited or any(n < 1 or n > len(hits) for n in cited):
        return extractive_answer(hits), "extractive"
    return answer, "llm"
